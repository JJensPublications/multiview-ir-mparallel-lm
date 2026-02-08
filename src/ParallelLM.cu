#include "ParallelLM.h"

#include <string.h>

#include "../common/utils_cuda.h"

#pragma region Kernels: Solver Helper
#ifdef CUDA_LM_SOLVE
__global__ void addLambdaAndCopyKernel(
    const double* __restrict__ srcJtJ, 
    double* __restrict__ dstJtJ, 
    int N, 
    double lambda) 
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < N && col < N) {
        double val = srcJtJ[row * N + col];
        if (row == col) {
            val += lambda;
        }
        dstJtJ[row * N + col] = val; // Store roughly as is (Upper/Lower agnostic since symmetric)
    }
}

__global__ void prepareRHSKernel(
    const double* __restrict__ srcGradient,
    double* __restrict__ dstRHS,
    int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        dstRHS[idx] = -srcGradient[idx];
    }
}

__global__ void updateParamsKernel(
    const double* __restrict__ currentParams,
    const double* __restrict__ delta,
    double* __restrict__ newParams,
    int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        newParams[idx] = currentParams[idx] + delta[idx];
    }
}
#endif
#pragma endregion

#pragma region Kernels: Error/Residuals
__device__
double computePointSqError(
    const double* pointsX,
    const double* pointsY,
    const double* homographies,
    int nbImages,
    int pointIdx,
    double lambda)
{
    double x_sum = 0.0;
    double y_sum = 0.0;
    int pointOffset = pointIdx * nbImages;

    // Pass 1: Averages
    for (int j = 0; j < nbImages; ++j) {
        double x = pointsX[pointOffset + j];
        double y = pointsY[pointOffset + j];
        
        const double* H = &homographies[j * 9];
        
        double wz = H[6]*x + H[7]*y + H[8];
        double wx = (H[0]*x + H[1]*y + H[2]) / wz;
        double wy = (H[3]*x + H[4]*y + H[5]) / wz;

        x_sum += wx;
        y_sum += wy;
    }

    double x_avg = x_sum / (double)nbImages;
    double y_avg = y_sum / (double)nbImages;

    // Pass 2: Squared Error
    double point_error = 0.0;
    for (int j = 0; j < nbImages; ++j) {
        double x = pointsX[pointOffset + j];
        double y = pointsY[pointOffset + j];
        
        const double* H = &homographies[j * 9];

        double wz = H[6]*x + H[7]*y + H[8];
        double wx = (H[0]*x + H[1]*y + H[2]) / wz;
        double wy = (H[3]*x + H[4]*y + H[5]) / wz;

        double dx = x_avg - wx;
        double dy = y_avg - wy;
        point_error += (lambda * dx * dx) + (dy * dy);
    }
    return point_error;
}

__global__
void computeErrorKernel(
    const double* __restrict__ pointsX, 
    const double* __restrict__ pointsY,
    const double* __restrict__ homographies,
    double* __restrict__ totalError,
    int nbImages, 
    int nbPoints, 
    double lambda) 
{
    extern __shared__ double s_data[];
    double* s_homs = s_data;
    // Reduction buffer starts after homographies
    double* s_reduce = s_data + nbImages * 9;

    for (int t = threadIdx.x; t < nbImages * 9; t += blockDim.x) {
        s_homs[t] = homographies[t];
    }
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double val = 0.0;
    if (i < nbPoints) {
        val = computePointSqError(pointsX, pointsY, s_homs, nbImages, i, lambda);
    }
    
    // Block Reduction
    s_reduce[threadIdx.x] = val;
    __syncthreads();
    
    for (unsigned int s = blockDim.x / 2; s > 0; s/=2) {
        if (threadIdx.x < s) {
            s_reduce[threadIdx.x] += s_reduce[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        atomicAdd(totalError, s_reduce[0]);
    }
}

__global__
void computeResidualsKernel(
    const double* __restrict__ pointsX, 
    const double* __restrict__ pointsY,
    const double* __restrict__ homographies,
    double* __restrict__ residuals,
    int nbImages, 
    int nbPoints, 
    double lambda) 
{
    extern __shared__ double s_homs[];
    for (int t = threadIdx.x; t < nbImages * 9; t += blockDim.x) {
        s_homs[t] = homographies[t];
    }
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nbPoints) return;

    // Residual r = sqrt(Error)
    double sqErr = computePointSqError(pointsX, pointsY, s_homs, nbImages, i, lambda);
    residuals[i] = sqrt(max(1e-20, sqErr)); // Avoid sqrt(0)
}
#pragma endregion

#ifdef CUDA_LM_HOMOGRAPHIES
#pragma region Kernels: Homographies
// Compute Euler angle rotation matrices on GPU
__device__
void deviceEulerAngle(const double x, const double y, const double z, double* R)
{
    // Returns a 3x3 matrix in row-major format
    // x rotation
    double cx = cos(x), sx = sin(x);
    double cy = cos(y), sy = sin(y);
    double cz = cos(z), sz = sin(z);
    
    // Euler angle order: Y-Z-X (Rx * Rz * Ry)
    // Build the combined rotation matrix
    // Rz * Ry first, then Rx
    
    // Rz * Ry intermediate result
    double ry00 = cy, ry01 = 0, ry02 = sy;
    double ry10 = 0, ry11 = 1, ry12 = 0;
    double ry20 = -sy, ry21 = 0, ry22 = cy;
    
    double rzy00 = cz * ry00 + (-sz) * ry10;
    double rzy01 = cz * ry01 + (-sz) * ry11;
    double rzy02 = cz * ry02 + (-sz) * ry12;
    double rzy10 = sz * ry00 + cz * ry10;
    double rzy11 = sz * ry01 + cz * ry11;
    double rzy12 = sz * ry02 + cz * ry12;
    
    double rzy20 = ry20, rzy21 = ry21, rzy22 = ry22;
    
    // Now Rx * (Rz*Ry)
    // Rx rotation matrix:
    // [1,    0,      0  ]
    // [0,  cos(x), -sin(x)]
    // [0,  sin(x),  cos(x)]
    // Result row 0: unchanged from rzy
    // Result row 1: cos(x)*rzy[1,*] - sin(x)*rzy[2,*]
    // Result row 2: sin(x)*rzy[1,*] + cos(x)*rzy[2,*]
    R[0] = rzy00;
    R[1] = rzy01;
    R[2] = rzy02;
    R[3] = cx * rzy10 - sx * rzy20;  // cos(x)*rzy10 - sin(x)*rzy20
    R[4] = cx * rzy11 - sx * rzy21;  // cos(x)*rzy11 - sin(x)*rzy21
    R[5] = cx * rzy12 - sx * rzy22;  // cos(x)*rzy12 - sin(x)*rzy22
    R[6] = sx * rzy10 + cx * rzy20;  // sin(x)*rzy10 + cos(x)*rzy20
    R[7] = sx * rzy11 + cx * rzy21;  // sin(x)*rzy11 + cos(x)*rzy21
    R[8] = sx * rzy12 + cx * rzy22;  // sin(x)*rzy12 + cos(x)*rzy22
}

// Multiply 3x3 matrices in row-major format
__device__
void deviceMatMul3x3(const double* A, const double* B, double* C)
{
    for(int i = 0; i < 3; i++) {
        for(int j = 0; j < 3; j++) {
            C[i*3 + j] = A[i*3 + 0] * B[0*3 + j] + 
                         A[i*3 + 1] * B[1*3 + j] + 
                         A[i*3 + 2] * B[2*3 + j];
        }
    }
}

// Invert 3x3 matrix (device)
__device__
void deviceInverse3x3(const double* A, double* Ainv)
{
    double det = A[0] * (A[4]*A[8] - A[5]*A[7]) -
                 A[1] * (A[3]*A[8] - A[5]*A[6]) +
                 A[2] * (A[3]*A[7] - A[4]*A[6]);
    
    if(det == 0.0) {
        Ainv[0] = Ainv[4] = Ainv[8] = 1.0;
        Ainv[1] = Ainv[2] = Ainv[3] = Ainv[5] = Ainv[6] = Ainv[7] = 0.0;
        return;
    }
    
    double invDet = 1.0 / det;
    Ainv[0] = (A[4]*A[8] - A[5]*A[7]) * invDet;
    Ainv[1] = (A[2]*A[7] - A[1]*A[8]) * invDet;
    Ainv[2] = (A[1]*A[5] - A[2]*A[4]) * invDet;
    Ainv[3] = (A[5]*A[6] - A[3]*A[8]) * invDet;
    Ainv[4] = (A[0]*A[8] - A[2]*A[6]) * invDet;
    Ainv[5] = (A[2]*A[3] - A[0]*A[5]) * invDet;
    Ainv[6] = (A[3]*A[7] - A[4]*A[6]) * invDet;
    Ainv[7] = (A[1]*A[6] - A[0]*A[7]) * invDet;
    Ainv[8] = (A[0]*A[4] - A[1]*A[3]) * invDet;
}

// Compute homographies for all images given parameters
// One thread per image
__global__
void computeHomographiesKernel(
    const double* params,
    const double* imageWidths,
    const double* imageHeights,
    double* homographies,
    int nbImages,
    unsigned int referenceImage)
{
    int imageId = blockIdx.x * blockDim.x + threadIdx.x;
    if(imageId >= nbImages) return;
    
    // Extract parameters for this image
    // params layout: [Rx0..RxN, Ry0..RyN, Rz0..RzN, alpha0..alphaN]
    double Rx = params[imageId];
    double Ry = params[imageId + nbImages];
    double Rz = params[imageId + 2 * nbImages];
    double alpha = params[imageId + 3 * nbImages];
    
    double imgWidth = imageWidths[imageId];
    double imgHeight = imageHeights[imageId];
    
    // Build Koriginal (focal length = sqrt(w^2 + h^2))
    double focalLength = sqrt(imgWidth * imgWidth + imgHeight * imgHeight);
    double Koriginal[9] = {
        focalLength, 0, 0,
        0, focalLength, 0,
        0, 0, 1
    };
    
    // Build Knew
    double Knew[9];
    for(int i = 0; i < 9; i++) Knew[i] = Koriginal[i];
    
    if(imageId != referenceImage) {
        double scale = pow(3.0, alpha);
        Knew[0] *= scale;
        Knew[4] *= scale;
    }
    
    // Build centering homography Hcenter
    double Hcenter[9] = {
        1, 0, -imgHeight / 2.0,
        0, 1, -imgWidth / 2.0,
        0, 0, 1
    };
    
    // Build rotation matrix R
    double R[9];
    if(imageId != referenceImage) {
        deviceEulerAngle(Rx, Ry, Rz, R);
    } else {
        deviceEulerAngle(0.0, Ry, Rz, R);
    }
    
    // Compute Koriginal_inv
    double Koriginal_inv[9];
    deviceInverse3x3(Koriginal, Koriginal_inv);
    
    // Compute H = HoutInv * Knew * R * Koriginal_inv * Hcenter
    // where HoutInv centers back to image center
    double HoutInv[9] = {
        1, 0, imageHeights[referenceImage] / 2.0,
        0, 1, imageWidths[referenceImage] / 2.0,
        0, 0, 1
    };
    
    // Temporary matrices for intermediate results
    double temp1[9], temp2[9], temp3[9];
    
    deviceMatMul3x3(Koriginal_inv, Hcenter, temp1);
    deviceMatMul3x3(R, temp1, temp2);
    deviceMatMul3x3(Knew, temp2, temp3);
    deviceMatMul3x3(HoutInv, temp3, &homographies[imageId * 9]);
}
#endif

#pragma endregion

#pragma region Kernels: Jacobian 

#ifdef CUDA_LM_JACOBI
// Perturb one parameter for Jacobian calculation
__global__ void perturbParamKernel(double* params, int paramIdx)
{
    double val = params[paramIdx];
    double delta = fmax(fmin(fabs(val)*1.0e-4, 1.0e-6), 1.0e-13); // cf multiple view geometry
    params[paramIdx] = val + delta;
}

// Fills one row of the Transposed Jacobian (one column of J)
// Corresponds to derivatives of all points w.r.t one parameter
__global__
void computeJacobianColumnKernel(
    const double* __restrict__ pointsX,
    const double* __restrict__ pointsY,
    const double* __restrict__ baseHomographies,
    const double* __restrict__ perturbedHomographies,
    const double* __restrict__ params, // Added to compute delta on GPU
    double* __restrict__ jacobianT, // N_params * nbPoints
    int nbImages,
    int nbPoints,
    int paramIdx,
    double lambda)
{
    extern __shared__ double s_data[];
    double* s_baseHoms = s_data;
    double* s_perturbedHoms = s_data + nbImages * 9;
    
    // Cooperative loading of homographies
    for(int t = threadIdx.x; t < nbImages * 9; t += blockDim.x) {
        s_baseHoms[t] = baseHomographies[t];
        s_perturbedHoms[t] = perturbedHomographies[t];
    }
    __syncthreads();
    
    int pointIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if(pointIdx >= nbPoints) return;

    // Compute derivative of residual = sqrt(Err)
    double baseErr = computePointSqError(pointsX, pointsY, s_baseHoms, nbImages, pointIdx, lambda);
    double pertErr = computePointSqError(pointsX, pointsY, s_perturbedHoms, nbImages, pointIdx, lambda);
    
    double r_base = sqrt(max(1e-20, baseErr));
    double r_pert = sqrt(max(1e-20, pertErr));
    
    double val = params[paramIdx];
    double delta = fmax(fmin(fabs(val)*1.0e-4, 1.0e-6), 1.0e-13);

    double deriv = (r_pert - r_base) / delta;
    
    // Store in Transposed Jacobian (Row = paramIdx)
    // Layout: paramIdx * nbPoints + pointIdx
    jacobianT[paramIdx * nbPoints + pointIdx] = deriv;
}

// Computes J^T * J
// Grid: N_params x N_params
// Each thread computes dot product of two rows of JacobianT
__global__
void computeJtJKernel(
    const double* __restrict__ jacobianT,
    double* __restrict__ JtJ,
    int nbParams,
    int nbPoints)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if(row >= nbParams || col >= nbParams) return;
    
    // Dot product of row 'row' and row 'col' of jacobianT
    // Both have length nbPoints
    double sum = 0.0;
    const double* rowPtr = &jacobianT[row * nbPoints];
    const double* colPtr = &jacobianT[col * nbPoints];
    
    for(int k = 0; k < nbPoints; k++) {
        sum += rowPtr[k] * colPtr[k];
    }
    
    JtJ[row * nbParams + col] = sum;
}

// Computes J^T * r
// Grid: N_params x 1
__global__
void computeGradientKernel(
    const double* __restrict__ jacobianT,
    const double* __restrict__ residuals,
    double* __restrict__ Jtr,
    int nbParams,
    int nbPoints)
{
    int paramIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if(paramIdx >= nbParams) return;
    
    double sum = 0.0;
    const double* rowPtr = &jacobianT[paramIdx * nbPoints];
    
    for(int k = 0; k < nbPoints; k++) {
        sum += rowPtr[k] * residuals[k];
    }
    
    Jtr[paramIdx] = sum;
}
#endif

#pragma endregion

#pragma region Main Orchestrator
int ParallelLM::minimize(Eigen::VectorXd &params, const double &goal, const unsigned int nbMaxIteration, const bool statVerbose)
{
    verbose = statVerbose;
    statisticNbIterations = statisticNbJacobianComputations = statisticsNbInnerIterations = 0;

    // Upload to GPUMem
    gpuData.uploadCorrespondences(correspondences);

#ifdef CUDA_LM_JACOBI
    // Prepare buffers
    Eigen::MatrixXd JtJ(params.size(), params.size());
    Eigen::VectorXd Jtr(params.size());

    // Compute JtJ and Jtr initially (Allocates buffers and computes d_baseHoms)
    // This MUST run before computeError(empty) because it initializes d_baseHoms
    computeJtJAndGradientGPU(params, JtJ, Jtr);

#ifdef CUDA_LM_SOLVE
    // Manually download JtJ for lambda initialization (skipped in computeJtJAndGradientGPU)
    GPU_ERRCHK(cudaMemcpy(JtJ.data(), gpuData.d_JtJ, params.size() * params.size() * sizeof(double), cudaMemcpyDeviceToHost));
#endif

    // Initial Error
    std::vector<Eigen::Matrix3d> emptyHomographies;
    double oldError = computeError(gpuData, emptyHomographies); // Uses d_baseHoms
    double initialError = oldError - goal;

    // Initialize lambda
    // lambda = 1.0e-3 * mean(diag(JtJ));
    double average = 0.0;
    for(unsigned int i=0; i<JtJ.rows(); ++i)
        average += JtJ(i,i);
    double lambda = 1.0e-3 * average/(double)JtJ.rows();

    double newError = 0;
    log_msg("InitError: {:.6g}", oldError);
    
    for(unsigned int iter=0; iter<nbMaxIteration; ++iter)
    {
        if (iter % 1000 == 0)
        {
            log_msg("Iter: {}/{}", iter, nbMaxIteration);
            if (iter != 0) log_msg("NewError: {:.6g}", newError);
        }

        // Recompute Jacobian/Gradient if we accepted a step
        if (iter > 0) {
            computeJtJAndGradientGPU(params, JtJ, Jtr, true);
        }
        
#ifdef CUDA_LM_SOLVE
        // GPU Side Solving (Keep data on GPU)
        unsigned int counter = 0;
        bool accepted = false;
        do {
             // 1. Solve on GPU -> result in gpuData.d_delta
             solveSystemGPU(params.size(), lambda);
             
             // 2. Update parameters on GPU: d_perturbedParams = d_params + d_delta
             int threads = 256;
             int blocks = (params.size() + 255)/threads;
             updateParamsKernel<<<blocks, threads>>>(
                 gpuData.d_params, 
                 gpuData.d_delta, 
                 gpuData.d_perturbedParams, 
                 params.size()
             );
             GPU_ERRCHK(cudaPeekAtLastError());
             
             // 3. Compute Homographies from perturbed
             computeHomographiesGPUDevice(gpuData.d_perturbedParams, gpuData.d_perturbedHoms);
             
             // 4. Error check (GPU accelerated)
             newError = computeError(gpuData, emptyHomographies, gpuData.d_perturbedHoms);
             
             // 5. Evaluate
             if(newError < oldError) 
             {
                 lambda /= 10.0;
                 oldError = newError;
                 
                 // Promote Trial to Accepted
                 cudaMemcpy(gpuData.d_params, gpuData.d_perturbedParams, params.size() * sizeof(double), cudaMemcpyDeviceToDevice);
                 cudaMemcpy(gpuData.d_baseHoms, gpuData.d_perturbedHoms, nbImages * 9 * sizeof(double), cudaMemcpyDeviceToDevice);
                 accepted = true;
             }
             else 
             {
                 lambda *= 10.0;
                 accepted = false;
             }
             
             ++counter;
             if(counter > 100){
                log_msg("{}", statistics("true", initialError, (oldError-goal)));
                // Sync Back to Host Params before returning
                cudaMemcpy(params.data(), gpuData.d_params, params.size() * sizeof(double), cudaMemcpyDeviceToHost);
                return 1;
            }
            ++statisticsNbInnerIterations;
            
        } while(accepted == false);
#else
        // Normal Equations: (JtJ + lambda*I) * delta = -Jtr
        Eigen::VectorXd stepRHS = -Jtr;

        // iteration to update lambda 
        unsigned int counter = 0;
        bool accepted = false;
        do{
            Eigen::MatrixXd Id(params.size(), params.size());
            Id.setIdentity();
            
            // Solve (H + lambda*I) * delta = -g
            Eigen::VectorXd delta = (JtJ + lambda*Id).llt().solve(stepRHS);

            // Update parameters
            Eigen::VectorXd newParams = params + delta;

            // Compute new error (only need error, not Jacobian)
            // Use d_perturbedParams as trial buffer
            cudaMemcpy(gpuData.d_perturbedParams, newParams.data(), newParams.size() * sizeof(double), cudaMemcpyHostToDevice);
            computeHomographiesGPUDevice(gpuData.d_perturbedParams, gpuData.d_perturbedHoms);
            
            // Check error of trial step
            // Pass d_perturbedHoms to override usage of d_baseHoms
            newError = computeError(gpuData, emptyHomographies, gpuData.d_perturbedHoms);
            
            // Check improvement
            if(newError < oldError) 
            {
                lambda /= 10.0;
                params = newParams;
                oldError = newError;
                // Update GPU base params
                cudaMemcpy(gpuData.d_params, params.data(), params.size() * sizeof(double), cudaMemcpyHostToDevice);
                // Update GPU base homographies
                cudaMemcpy(gpuData.d_baseHoms, gpuData.d_perturbedHoms, nbImages * 9 * sizeof(double), cudaMemcpyDeviceToDevice);
                accepted = true;
            }else
            {
                lambda *= 10.0;
                accepted = false;
            }

            ++counter;
            if(counter > 100){
                log_msg("{}", statistics("true", initialError, (oldError-goal)));
                return 1;
            }
            ++statisticsNbInnerIterations;

        }while(accepted == false); // end of an iteration
#endif

        ++statisticNbIterations;
    }

    log_msg("{}", statistics("false", initialError, (oldError-goal)));
#ifdef CUDA_LM_SOLVE
    // Sync Back to Host Params before returning
    cudaMemcpy(params.data(), gpuData.d_params, params.size() * sizeof(double), cudaMemcpyDeviceToHost);
#endif
    return 1;
#else
    // Init Error
#if defined(CUDA_LM_HOMOGRAPHIES)
    // Allocate GPU buffers if not present
    if (!gpuData.d_params) GPU_ERRCHK(cudaMalloc(&gpuData.d_params, params.size() * sizeof(double)));
    if (!gpuData.d_baseHoms) GPU_ERRCHK(cudaMalloc(&gpuData.d_baseHoms, nbImages * 9 * sizeof(double)));
    if (!gpuData.d_perturbedParams) GPU_ERRCHK(cudaMalloc(&gpuData.d_perturbedParams, params.size() * sizeof(double)));
    if (!gpuData.d_perturbedHoms) GPU_ERRCHK(cudaMalloc(&gpuData.d_perturbedHoms, nbImages * 9 * sizeof(double)));

    std::vector<Eigen::Matrix3d> homographies; // Empty for GPU path
    GPU_ERRCHK(cudaMemcpy(gpuData.d_params, params.data(), params.size() * sizeof(double), cudaMemcpyHostToDevice));
    computeHomographiesGPUDevice(gpuData.d_params, gpuData.d_baseHoms);
    double oldError = computeError(gpuData, homographies, gpuData.d_baseHoms);
#else
    std::vector<Eigen::Matrix3d> homographies(nbImages);
    computeHomographies(params,homographies);
    double oldError = computeError(gpuData, homographies);
#endif
    double initialError = oldError - goal;

    Eigen::MatrixXd jacobi;
#ifdef FULL_CPU_JACOBIAN
    // Pre-calculate to resize Jacobian properly
    // We assume params are initialized enough to compute
    // Note: This relies on computeResidualJacobian handling resizing if we just pass an empty one, 
    // OR we size it here. Let's size it here.
    // However, we need 'homographies' which were computed above.
    Eigen::VectorXd initialResiduals = computeResiduals(homographies);
    jacobi.resize(initialResiduals.size(), params.size());
    computeResidualJacobian(params, jacobi, initialResiduals);
#else
    jacobi.resize(1, params.size());
    computeJacobi(params, jacobi, oldError);
#endif

    Eigen::MatrixXd N(jacobi.transpose()*jacobi);
    double average = 0.0;
    for(unsigned int i=0; i<N.rows(); ++i)
        average += N(i,i);
    double lambda = 1.0e-3 * average/(double)N.rows();

    double newError = 0;
    log_msg("InitError: {:.6g}", oldError);
    for(unsigned int iter=0; iter<nbMaxIteration; ++iter)
    {
        if (iter % 1000 == 0)
        {
            log_msg("Iter: {}/{}", iter, nbMaxIteration);
            if (iter != 0) log_msg("NewError: {:.6g}", newError);
        }

        // Error (and jacobi if needed)
        // Note: computeResidualJacobian recomputes residuals internally if needed or we pass them?
        // My implementation of computeResidualJacobian consumes 'currentResiduals'.
        // So we need to compute them first.
        
        Eigen::VectorXd solverRHS;
        double epsilon = goal - oldError;
        
        if (iter > 0) {
#ifdef FULL_CPU_JACOBIAN
            std::vector<Eigen::Matrix3d> curHoms(nbImages);
            computeHomographies(params, curHoms);
            Eigen::VectorXd curRes = computeResiduals(curHoms);
            computeResidualJacobian(params, jacobi, curRes);
#else
            computeJacobi(params, jacobi, oldError);
#endif
        }

#ifdef FULL_CPU_JACOBIAN
         // Re-get residuals for RHS if iter==0 or just computed
         // Optimization: We just computed them inside the iter > 0 block or init. 
         // But capturing them cleanly:
         std::vector<Eigen::Matrix3d> curHoms(nbImages);
         computeHomographies(params, curHoms);
         Eigen::VectorXd curRes = computeResiduals(curHoms);
         solverRHS = -curRes; 
#else
         solverRHS = jacobi.transpose() * epsilon;
#endif

        // iteration to update lambda if not adapted
        unsigned int counter = 0;
        bool accepted = false; // true if an iteration makes improvement
        do{
            // find delta
            Eigen::VectorXd delta(params.size());
            Eigen::MatrixXd Id(jacobi.transpose()*jacobi);
            Id.setIdentity();
            
#ifdef FULL_CPU_JACOBIAN
            delta = (jacobi.transpose()*jacobi + lambda*Id).llt().solve(jacobi.transpose()*solverRHS);
#else
            delta = (jacobi.transpose()*jacobi + lambda*Id).llt().solve(solverRHS);
#endif

            // update parameters
            Eigen::VectorXd newParams(params + delta);

            // compute new error vector
#if defined(CUDA_LM_HOMOGRAPHIES)
            std::vector<Eigen::Matrix3d> newHomographies;
            GPU_ERRCHK(cudaMemcpy(gpuData.d_perturbedParams, newParams.data(), newParams.size() * sizeof(double), cudaMemcpyHostToDevice));
            computeHomographiesGPUDevice(gpuData.d_perturbedParams, gpuData.d_perturbedHoms);
            newError = computeError(gpuData, newHomographies, gpuData.d_perturbedHoms);
#else
            std::vector<Eigen::Matrix3d> newHomographies(nbImages);
            computeHomographies(newParams,newHomographies);
            newError = computeError(gpuData, newHomographies);
#endif
            double epsilon2 = goal-newError;

            // compare error
            if(epsilon2 * epsilon2 < epsilon * epsilon) // if better
            {
                lambda /= 10.0;
                oldError = newError;
                params = newParams;
                accepted = true;
            }else
            {
                lambda *= 10.0;
                accepted = false;
            }

            // counter
            ++counter;
            if(counter > 100){
                log_msg("{}", statistics("true", initialError, (oldError-goal)));
                return 1;
            }
            ++statisticsNbInnerIterations;

        }while(accepted == false); // end of an iteration

        ++statisticNbIterations;
    }

    log_msg("{}", statistics("false", initialError, (oldError-goal)));
    return 1;
#endif
}
#pragma endregion

#pragma region Error Orchestrator
double ParallelLM::computeError(GpuOptimizationData& data, std::vector<Eigen::Matrix3d> homographies, double* d_overrideHomographies)
{
    double lambda = 0.01;

    // If homographies provided (CPU vector), upload them
    if(!homographies.empty()) {
        // If homographies buffer not allocated, allocate it
        if(!data.d_homographies) {
            GPU_ERRCHK(cudaMalloc(&data.d_homographies, data.nbImages * 9 * sizeof(double)));
        }
        
        std::vector<double> h_homs;
        for(const auto& H : homographies) {
            Eigen::Matrix3d H_col = H.transpose();
            for(int i=0; i<9; ++i) h_homs.push_back(H_col.data()[i]);
        }
        GPU_ERRCHK(cudaMemcpy(data.d_homographies, h_homs.data(), h_homs.size() * sizeof(double), cudaMemcpyHostToDevice));
    } else {
        // Use GPU resident homographies.
        // If d_overrideHomographies provided, use that (e.g. trial step)
        // Else use d_baseHoms (accepted step)
        double* sourceHoms = d_overrideHomographies ? d_overrideHomographies : data.d_baseHoms;
        
        if(!data.d_homographies) {
            GPU_ERRCHK(cudaMalloc(&data.d_homographies, data.nbImages * 9 * sizeof(double)));
        }
        
        // Copy to d_homographies used by kernel
        // Note: d_baseHoms or d_perturbedHoms might ALREADY be the same pointer if we managed it differently,
        // but here we copy to the dedicated 'd_homographies' buffer to be safe/consistent.
        GPU_ERRCHK(cudaMemcpy(data.d_homographies, sourceHoms, data.nbImages * 9 * sizeof(double), cudaMemcpyDeviceToDevice));
    }

    int threadsPerBlock = 256;
    int blocks = (data.nbPoints + threadsPerBlock - 1) / threadsPerBlock;
    // Shared mem: Homographies + Block Reduction Buffer
    size_t sharedMemSize = (data.nbImages * 9 + threadsPerBlock) * sizeof(double);

    // Reset accumulator
    GPU_ERRCHK(cudaMemset(data.d_totalError, 0, sizeof(double)));

    computeErrorKernel<<<blocks, threadsPerBlock, sharedMemSize>>>(
        data.d_pointsX, data.d_pointsY, data.d_homographies, 
        data.d_totalError, data.nbImages, data.nbPoints, lambda
    );

    // Check for launch errors
    GPU_ERRCHK(cudaPeekAtLastError());
    GPU_ERRCHK(cudaDeviceSynchronize());

    double totalError = 0;
    GPU_ERRCHK(cudaMemcpy(&totalError, data.d_totalError, sizeof(double), cudaMemcpyDeviceToHost));

    return totalError;
}

#ifdef FULL_CPU_JACOBIAN
Eigen::VectorXd ParallelLM::computeResiduals(const std::vector<Eigen::Matrix3d> &homographies)
{
    // 1. Upload Homographies
    if(!homographies.empty()) {
        if(!gpuData.d_homographies) {
            GPU_ERRCHK(cudaMalloc(&gpuData.d_homographies, gpuData.nbImages * 9 * sizeof(double)));
        }
        std::vector<double> h_homs;
        h_homs.reserve(homographies.size() * 9);
        for(const auto& H : homographies) {
            Eigen::Matrix3d H_col = H.transpose();
            for(int i=0; i<9; ++i) h_homs.push_back(H_col.data()[i]);
        }
        GPU_ERRCHK(cudaMemcpy(gpuData.d_homographies, h_homs.data(), h_homs.size() * sizeof(double), cudaMemcpyHostToDevice));
    }
    
    // 2. Allocate Residuals buffer if needed
    if(!gpuData.d_Residuals) {
        GPU_ERRCHK(cudaMalloc(&gpuData.d_Residuals, gpuData.nbPoints * sizeof(double)));
    }
    
    // 3. Launch Kernel
    int threadsPerBlock = 256;
    int blocks = (gpuData.nbPoints + threadsPerBlock - 1) / threadsPerBlock;
    size_t sharedMemSize = gpuData.nbImages * 9 * sizeof(double);
    double lambda = 0.01;
    
    computeResidualsKernel<<<blocks, threadsPerBlock, sharedMemSize>>>(
        gpuData.d_pointsX,
        gpuData.d_pointsY,
        gpuData.d_homographies,
        gpuData.d_Residuals,
        gpuData.nbImages,
        gpuData.nbPoints,
        lambda
    );
    GPU_ERRCHK(cudaPeekAtLastError());
    
    // 4. Download
    Eigen::VectorXd residuals(gpuData.nbPoints);
    GPU_ERRCHK(cudaMemcpy(residuals.data(), gpuData.d_Residuals, gpuData.nbPoints * sizeof(double), cudaMemcpyDeviceToHost));
    
    return residuals;
}
#endif
#pragma endregion

#ifdef CUDA_LM_JACOBI
#pragma region Jacobian/Hessian Orchestrator
void ParallelLM::computeJtJAndGradientGPU(const Eigen::VectorXd &params, Eigen::MatrixXd &JtJ, Eigen::VectorXd &Jtr, bool paramsOnGPU)
{
    ++statisticNbJacobianComputations;
    double lambda = 0.01;
    
    int pointThreadsPerBlock = 256;
    gpuData.allocateJacobianBuffers(nbImages, gpuData.nbPoints, pointThreadsPerBlock);
    
    // Upload params
    if (!paramsOnGPU) {
        cudaMemcpy(gpuData.d_params, params.data(), params.size() * sizeof(double), cudaMemcpyHostToDevice);
        
        // 1. Compute Base Homographies
        computeHomographiesGPUDevice(gpuData.d_params, gpuData.d_baseHoms);
    }
    
    // 2. Compute Base Residuals (for Gradient)
    int blocks = (gpuData.nbPoints + pointThreadsPerBlock - 1) / pointThreadsPerBlock;
    size_t sharedMemSize = nbImages * 9 * sizeof(double);
    computeResidualsKernel<<<blocks, pointThreadsPerBlock, sharedMemSize>>>(
        gpuData.d_pointsX, gpuData.d_pointsY, gpuData.d_baseHoms,
        gpuData.d_Residuals, nbImages, gpuData.nbPoints, lambda
    );
    GPU_ERRCHK(cudaPeekAtLastError());

    // 3. Compute Jacobian (Columns)
    cudaStream_t streams[gpuData.BATCH_SIZE];
    for(int i = 0; i < gpuData.BATCH_SIZE; i++) cudaStreamCreate(&streams[i]);

    int homThreads = 128;
    int homBlocks = (nbImages + homThreads - 1) / homThreads;
    size_t jacSharedMem = nbImages * 18 * sizeof(double);

    for(unsigned int batchStart = 0; batchStart < params.size(); batchStart += gpuData.BATCH_SIZE)
    {
        int batchSize = std::min((unsigned int)gpuData.BATCH_SIZE, (unsigned int)(params.size() - batchStart));
        
        for(int b = 0; b < batchSize; b++) {
            unsigned int paramIdx = batchStart + b;
            
            // Prepare perturbed params for this stream
            cudaMemcpyAsync(gpuData.d_perturbedParams_batch[b], gpuData.d_params, 
                           params.size() * sizeof(double), cudaMemcpyDeviceToDevice, streams[b]);
            
            // Perturb value on GPU (replaces host-side calc + upload)
            perturbParamKernel<<<1, 1, 0, streams[b]>>>(gpuData.d_perturbedParams_batch[b], paramIdx);
            
            // Compute perturbed homographies
            // Calling kernel directly because we are in streams
            computeHomographiesKernel<<<homBlocks, homThreads, 0, streams[b]>>>(
                gpuData.d_perturbedParams_batch[b], gpuData.d_imageWidths, gpuData.d_imageHeights,
                gpuData.d_perturbedHoms_batch[b], nbImages, referenceImage
            );

            // Compute Jacobian Column (Row in Memory)
            computeJacobianColumnKernel<<<blocks, pointThreadsPerBlock, jacSharedMem, streams[b]>>>(
                gpuData.d_pointsX, gpuData.d_pointsY,
                gpuData.d_baseHoms, gpuData.d_perturbedHoms_batch[b],
                gpuData.d_params,
                gpuData.d_JacobianT,
                nbImages, gpuData.nbPoints, paramIdx, lambda
            );
        }
    }
    
    for(int i = 0; i < gpuData.BATCH_SIZE; i++) {
        cudaStreamSynchronize(streams[i]);
        cudaStreamDestroy(streams[i]);
    }

    // 4. Compute JtJ and Jtr
    dim3 gridJtJ((params.size() + 15)/16, (params.size() + 15)/16);
    dim3 blockJtJ(16, 16);
    computeJtJKernel<<<gridJtJ, blockJtJ>>>(gpuData.d_JacobianT, gpuData.d_JtJ, params.size(), gpuData.nbPoints);
    GPU_ERRCHK(cudaPeekAtLastError());

    dim3 gridGrad((params.size() + 255)/256);
    dim3 blockGrad(256);
    computeGradientKernel<<<gridGrad, blockGrad>>>(gpuData.d_JacobianT, gpuData.d_Residuals, gpuData.d_Jtr, params.size(), gpuData.nbPoints);
    GPU_ERRCHK(cudaPeekAtLastError());

    // 5. Download Results
#ifndef CUDA_LM_SOLVE
    GPU_ERRCHK(cudaDeviceSynchronize()); // Wait for JtJ/Grad
    
    cudaMemcpy(JtJ.data(), gpuData.d_JtJ, params.size() * params.size() * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(Jtr.data(), gpuData.d_Jtr, params.size() * sizeof(double), cudaMemcpyDeviceToHost);
#endif
}
#pragma endregion
#endif

#pragma region CPU Jacobi
// Here as it might use GPU homographies
#ifdef FULL_CPU_JACOBIAN
void ParallelLM::computeResidualJacobian(const Eigen::VectorXd &params, Eigen::MatrixXd &jacobi, const Eigen::VectorXd &currentResiduals)
{
  // statistic
  ++statisticNbJacobianComputations;

  Eigen::VectorXd tempParams(params);

  // can be computed column per column
  for(unsigned int j=0; j<params.size(); ++j)
  {
    double delta = std::max(std::min(std::fabs(params[j])*1.0e-4,1.0e-6),1.0e-13); // cf multiple view geometry, 2nd ed., page 602

    tempParams = params;
    tempParams[j] += delta;                  // P'[j] = P[j] + delta
    
    std::vector<Eigen::Matrix3d> leDifferentHomographies(nbImages);

#ifdef CUDA_LM_HOMOGRAPHIES
    // GPU Path
    if (!gpuData.d_params) GPU_ERRCHK(cudaMalloc(&gpuData.d_params, params.size() * sizeof(double)));
    if (!gpuData.d_perturbedHoms) GPU_ERRCHK(cudaMalloc(&gpuData.d_perturbedHoms, nbImages * 9 * sizeof(double)));

    GPU_ERRCHK(cudaMemcpy(gpuData.d_params, tempParams.data(), tempParams.size() * sizeof(double), cudaMemcpyHostToDevice));
    
    computeHomographiesGPUDevice(gpuData.d_params, gpuData.d_perturbedHoms);

    // Download homographies for computeResiduals (CPU)
    std::vector<double> h_homs(nbImages * 9);
    GPU_ERRCHK(cudaMemcpy(h_homs.data(), gpuData.d_perturbedHoms, nbImages * 9 * sizeof(double), cudaMemcpyDeviceToHost));
    
    for(unsigned int i=0; i<nbImages; ++i) {
        // Map row-major GPU result to Eigen matrix
        Eigen::Matrix<double, 3, 3, Eigen::RowMajor> H_row = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(&h_homs[i*9]);
        leDifferentHomographies[i] = H_row;
    }
#else
    computeHomographies(tempParams, leDifferentHomographies);
#endif
    
    Eigen::VectorXd resTmp = computeResiduals(leDifferentHomographies);
    jacobi.col(j) = (resTmp - currentResiduals) / delta;
  }
}
#endif

// Note: This isn't optimized
void ParallelLM::computeJacobi(const Eigen::VectorXd &params, Eigen::MatrixXd &jacobi, double Xcurrent)
{
    // statistic
    ++statisticNbJacobianComputations;

    // Jacobian computation
    Eigen::VectorXd tempParams(params);

    // can be computed column per column
    for(unsigned int j=0; j<params.size(); ++j)
    {
        double delta = std::max(std::min(std::fabs(params[j])*1.0e-4,1.0e-6),1.0e-13); // cf multiple view geometry, 2nd ed., page 602

        tempParams = params;
        tempParams[j] += delta;                  // P'[j] = P[j] + delta
        
        double Xtmp;
        std::vector<Eigen::Matrix3d> leDifferentHomographies(nbImages);

#ifdef CUDA_LM_HOMOGRAPHIES
        // GPU Path
        if (!gpuData.d_params) GPU_ERRCHK(cudaMalloc(&gpuData.d_params, params.size() * sizeof(double)));
        // We can reuse d_perturbedHoms for the temporary calculation
        if (!gpuData.d_perturbedHoms) GPU_ERRCHK(cudaMalloc(&gpuData.d_perturbedHoms, nbImages * 9 * sizeof(double)));

        GPU_ERRCHK(cudaMemcpy(gpuData.d_params, tempParams.data(), tempParams.size() * sizeof(double), cudaMemcpyHostToDevice));
        computeHomographiesGPUDevice(gpuData.d_params, gpuData.d_perturbedHoms);
        
        // Pass empty cpu vector, and the GPU homography pointer (pass as override)
        Xtmp = computeError(gpuData, leDifferentHomographies, gpuData.d_perturbedHoms);
#else
        computeHomographies(tempParams, leDifferentHomographies);
        Xtmp = computeError(gpuData, leDifferentHomographies);// f(P')
#endif

        Xtmp = (Xtmp - Xcurrent) / delta;  // for every line i : dX_i/da_j

        jacobi.col(j)[0] = Xtmp;
    }
}
#pragma endregion

#ifdef CUDA_LM_HOMOGRAPHIES
#pragma region Homographies Orchestrator
// GPU-only homography computation (keeps results on device)
// Used during optimization loop where we need homographies to stay on GPU
void ParallelLM::computeHomographiesGPUDevice(double* d_params, double* d_homographies)
{
    int threadsPerBlock = 128;
    int blocks = (nbImages + threadsPerBlock - 1) / threadsPerBlock;
    
    // Ensure image dimensions are uploaded
    if(!gpuData.d_imageWidths) {
        std::vector<double> widthsVec(nbImages), heightsVec(nbImages);
        for(int i = 0; i < nbImages; i++) {
            widthsVec[i] = imageWidth[i];
            heightsVec[i] = imageHeight[i];
        }
        gpuData.uploadImageDimensions(widthsVec, heightsVec);
    }
    
    computeHomographiesKernel<<<blocks, threadsPerBlock>>>(
        d_params, gpuData.d_imageWidths, gpuData.d_imageHeights,
        d_homographies, nbImages, referenceImage
    );
    GPU_ERRCHK(cudaPeekAtLastError());
    GPU_ERRCHK(cudaDeviceSynchronize());
}
#endif
#pragma endregion

#pragma region GPU Solver Orchestrator
#ifdef CUDA_LM_SOLVE
void ParallelLM::solveSystemGPU(int paramSize, double lambda)
{
    // 1. Prepare (JtJ + lambda) in d_systemMatrix
    dim3 block(16, 16);
    dim3 grid((paramSize + 15)/16, (paramSize + 15)/16);
    
    addLambdaAndCopyKernel<<<grid, block>>>(gpuData.d_JtJ, gpuData.d_systemMatrix, paramSize, lambda);
    
    // 2. Prepare RHS (-g) in d_delta (which will be overwritten by solution)
    int threads = 256;
    int blocks = (paramSize + 255)/256;
    prepareRHSKernel<<<blocks, threads>>>(gpuData.d_Jtr, gpuData.d_delta, paramSize);
    
    GPU_ERRCHK(cudaPeekAtLastError());
    
    // 3. Cholesky Factorization (POTRF)
    // d_systemMatrix replaced by L
    CUSOLVER_CHECK(cusolverDnDpotrf(
        gpuData.solverHandle, 
        CUBLAS_FILL_MODE_LOWER, 
        paramSize, 
        gpuData.d_systemMatrix, 
        paramSize, 
        (double*)gpuData.d_solverWork, 
        (int)(gpuData.solverWorkSize / sizeof(double)), 
        gpuData.d_solverInfo
    ));
    
    // 4. Solve (POTRS)
    // solves A*X = B. B is d_delta. Result X overwrites B.
    CUSOLVER_CHECK(cusolverDnDpotrs(
        gpuData.solverHandle, 
        CUBLAS_FILL_MODE_LOWER, 
        paramSize, 
        1, /* mrhs */
        gpuData.d_systemMatrix, 
        paramSize, 
        gpuData.d_delta, 
        paramSize, 
        gpuData.d_solverInfo
    ));
}
#endif
#pragma endregion