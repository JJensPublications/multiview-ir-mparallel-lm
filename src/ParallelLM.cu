#include "ParallelLM.h"

#include <string.h>
#include <thrust/device_ptr.h>
#include <thrust/reduce.h>

#include "../common/utils_cuda.h"

#ifdef CUDA_LM_SOLVE
#define CUSOLVER_CHECK(call) \
    do { \
        cusolverStatus_t err = call; \
        if (err != CUSOLVER_STATUS_SUCCESS) { \
            printf("CUSOLVER error at %s:%d\n", __FILE__, __LINE__); \
        } \
    } while (0)
#endif

#pragma region GPU Upload
void GpuOptimizationData::uploadCorrespondences(const std::vector<Eigen::MatrixXd>& correspondences) {
    nbPoints = correspondences[0].rows();
    nbImages = correspondences.size();
    size_t totalElements = nbPoints * nbImages;

    std::vector<double> h_x(totalElements), h_y(totalElements);
    for(int i = 0; i < nbPoints; ++i) {
        for(int j = 0; j < nbImages; ++j) {
            h_x[i * nbImages + j] = correspondences[j](i, 0);
            h_y[i * nbImages + j] = correspondences[j](i, 1);
        }
    }

    cudaMalloc(&d_pointsX, totalElements * sizeof(double));
    cudaMalloc(&d_pointsY, totalElements * sizeof(double));
    cudaMalloc(&d_partialErrors, nbPoints * sizeof(double));

    cudaMemcpy(d_pointsX, h_x.data(), totalElements * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pointsY, h_y.data(), totalElements * sizeof(double), cudaMemcpyHostToDevice);
}

void GpuOptimizationData::uploadImageDimensions(const std::vector<double>& widths, const std::vector<double>& heights) {
    if(d_imageWidths) cudaFree(d_imageWidths);
    if(d_imageHeights) cudaFree(d_imageHeights);
    
    cudaMalloc(&d_imageWidths, widths.size() * sizeof(double));
    cudaMalloc(&d_imageHeights, heights.size() * sizeof(double));
    
    cudaMemcpy(d_imageWidths, widths.data(), widths.size() * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_imageHeights, heights.data(), heights.size() * sizeof(double), cudaMemcpyHostToDevice);
}

void GpuOptimizationData::allocateJacobianBuffers(int nbImagesParam, int nbPointsParam, int pointThreadsPerBlock) {
    // Only allocate if not already done
    if(d_params != nullptr) return;
    
    nbImages = nbImagesParam;
    nbPoints = nbPointsParam;
    
    // Calculate block count for Jacobian computation
    pointBlocks = (nbPoints + pointThreadsPerBlock - 1) / pointThreadsPerBlock;
    
    // Allocate parameter buffers
    cudaMalloc(&d_params, nbImagesParam * 4 * sizeof(double));  // 4 params per image
    cudaMalloc(&d_perturbedParams, nbImagesParam * 4 * sizeof(double));
    
    // Allocate homography buffers
    cudaMalloc(&d_baseHoms, nbImagesParam * 9 * sizeof(double));
    cudaMalloc(&d_perturbedHoms, nbImagesParam * 9 * sizeof(double));
    
    // Allocate result buffer
    cudaMalloc(&d_blockResults, pointBlocks * sizeof(double));

    // Allocate Full Jacobian / Hessian buffers
    // N = nbImagesParam * 4
    // M = nbPointsParam
    size_t N = nbImagesParam * 4;
    size_t M = nbPointsParam;
    cudaMalloc(&d_JacobianT, N * M * sizeof(double));
    cudaMalloc(&d_Residuals, M * sizeof(double));
    cudaMalloc(&d_JtJ, N * N * sizeof(double));
    cudaMalloc(&d_Jtr, N * sizeof(double));
    
#ifdef CUDA_LM_SOLVE
    if(!solverHandle) {
        CUSOLVER_CHECK(cusolverDnCreate(&solverHandle));
        cudaMalloc(&d_systemMatrix, N * N * sizeof(double));
        cudaMalloc(&d_delta, N * sizeof(double));
        cudaMalloc(&d_solverInfo, sizeof(int));
        
        // Query workspace size for POTRF (Cholesky)
        int Lwork = 0;
        int N_int = (int)N;
        CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
            solverHandle, CUBLAS_FILL_MODE_LOWER, N_int, 
            d_systemMatrix, N_int, &Lwork));
        
        solverWorkSize = Lwork * sizeof(double); // usually returned in element count for this API, double check docs. 
        // Docs say: Lwork is number of elements.
        cudaMalloc(&d_solverWork, solverWorkSize);
    }
#endif

    // Allocate batched buffers (4 parallel streams)
    for(int i = 0; i < BATCH_SIZE; i++) {
        cudaMalloc(&d_perturbedParams_batch[i], nbImagesParam * 4 * sizeof(double));
        cudaMalloc(&d_perturbedHoms_batch[i], nbImagesParam * 9 * sizeof(double));
        cudaMalloc(&d_blockResults_batch[i], pointBlocks * sizeof(double));
    }
}
#pragma endregion

#pragma region Constructors and Destructors
ParallelLM::ParallelLM( const std::vector<Eigen::MatrixXd> &PointCorresp,
                        const Eigen::VectorXd imageWidths, const Eigen::VectorXd imageHeights,
                        const unsigned int referenceImageId)
                        :   correspondences(PointCorresp),
                            imageWidth(imageWidths),
                            imageHeight(imageHeights),
                            referenceImage(referenceImageId), 
                            nbImages(correspondences.size()){}

GpuOptimizationData::~GpuOptimizationData() {
    if(d_pointsX) cudaFree(d_pointsX);
    if(d_pointsY) cudaFree(d_pointsY);
    if(d_partialErrors) cudaFree(d_partialErrors);
    if(d_homographies) cudaFree(d_homographies);
    if(d_imageWidths) cudaFree(d_imageWidths);
    if(d_imageHeights) cudaFree(d_imageHeights);
    if(d_params) cudaFree(d_params);
    if(d_perturbedParams) cudaFree(d_perturbedParams);
    if(d_baseHoms) cudaFree(d_baseHoms);
    if(d_perturbedHoms) cudaFree(d_perturbedHoms);
    if(d_blockResults) cudaFree(d_blockResults);
    
    if(d_JacobianT) cudaFree(d_JacobianT);
    if(d_Residuals) cudaFree(d_Residuals);
    if(d_JtJ) cudaFree(d_JtJ);
    if(d_Jtr) cudaFree(d_Jtr);

#ifdef CUDA_LM_SOLVE
    if(solverHandle) cusolverDnDestroy(solverHandle);
    if(d_systemMatrix) cudaFree(d_systemMatrix);
    if(d_delta) cudaFree(d_delta);
    if(d_solverInfo) cudaFree(d_solverInfo);
    if(d_solverWork) cudaFree(d_solverWork);
#endif

    // Free batched buffers
    for(int i = 0; i < BATCH_SIZE; i++) {
        if(d_perturbedParams_batch[i]) cudaFree(d_perturbedParams_batch[i]);
        if(d_perturbedHoms_batch[i]) cudaFree(d_perturbedHoms_batch[i]);
        if(d_blockResults_batch[i]) cudaFree(d_blockResults_batch[i]);
    }
}
#pragma endregion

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
    double* __restrict__ partialErrors,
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

    partialErrors[i] = computePointSqError(pointsX, pointsY, s_homs, nbImages, i, lambda);
}
#pragma endregion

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
    // params layout: [Rx0, Ry0, Rz0, alpha0, Rx1, Ry1, Rz1, alpha1, ...]
    double Rx = params[imageId * 4 + 0];
    double Ry = params[imageId * 4 + 1];
    double Rz = params[imageId * 4 + 2];
    double alpha = params[imageId * 4 + 3];
    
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
#pragma endregion

#pragma region Kernels: Jacobian 

// Fills one row of the Transposed Jacobian (one column of J)
// Corresponds to derivatives of all points w.r.t one parameter
__global__
void computeJacobianColumnKernel(
    const double* __restrict__ pointsX,
    const double* __restrict__ pointsY,
    const double* __restrict__ baseHomographies,
    const double* __restrict__ perturbedHomographies,
    double* __restrict__ jacobianT, // N_params * nbPoints
    int nbImages,
    int nbPoints,
    int paramIdx,
    double delta,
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

#pragma endregion

#pragma region Host Orchestrator
int ParallelLM::minimize(Eigen::VectorXd &params, const double &goal, const unsigned int nbMaxIteration, const bool statVerbose)
{
    verbose = statVerbose;
    statisticNbIterations = statisticNbJacobianComputations = statisticsNbInnerIterations = 0;

    // Upload to/Prepare GPUMem
    gpuData.uploadCorrespondences(correspondences);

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
    // TODO figure out this d_baseHoms
    std::vector<Eigen::Matrix3d> emptyHomographies;
    double rawError = computeError(gpuData, emptyHomographies); // Uses d_baseHoms
    double initialError = rawError - goal;

    // Initialize lambda
    // lambda = 1.0e-3 * mean(diag(JtJ));
    double average = 0.0;
    for(unsigned int i=0; i<JtJ.rows(); ++i)
        average += JtJ(i,i);
    double lambda = 1.0e-3 * average/(double)JtJ.rows();

    double newError = 0;
    std::cout << "InitError: " << rawError  << std::endl;
    
    for(unsigned int iter=0; iter<nbMaxIteration; ++iter)
    {
        if (iter % 1000 == 0 && verbose)
        {
            std::cout << "Iter: " << iter << "/" << nbMaxIteration << std::endl;
            if (iter != 0) std::cout << "NewError: " << newError  << std::endl;
        }

        // Recompute Jacobian/Gradient if we accepted a step
        if (iter > 0) {
            computeJtJAndGradientGPU(params, JtJ, Jtr);
            rawError = computeError(gpuData, emptyHomographies);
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
             if(newError < rawError) 
             {
                 lambda /= 10.0;
                 
                 // Promote Trial to Accepted
                 cudaMemcpy(gpuData.d_params, gpuData.d_perturbedParams, params.size() * sizeof(double), cudaMemcpyDeviceToDevice);
                 cudaMemcpy(gpuData.d_baseHoms, gpuData.d_perturbedHoms, nbImages * 9 * sizeof(double), cudaMemcpyDeviceToDevice);
                 
                 // Sync Back to Host Params (Needed for outer loop JtJ check or result return)
                 cudaMemcpy(params.data(), gpuData.d_params, params.size() * sizeof(double), cudaMemcpyDeviceToHost);
                 accepted = true;
             }
             else 
             {
                 lambda *= 10.0;
                 accepted = false;
             }
             
             ++counter;
             if(counter > 100){
                if(verbose) std::cout << statistics("true", initialError, (rawError-goal));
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
            Eigen::VectorXd delta = (JtJ + lambda*Id).ldlt().solve(stepRHS);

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
            if(newError < rawError) 
            {
                lambda /= 10.0;
                params = newParams;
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
            return 1;

            ++counter;
            if(counter > 100){
                if(verbose) std::cout << statistics("true", initialError, (rawError-goal));
                return 1;
            }
            ++statisticsNbInnerIterations;

        }while(accepted == false); // end of an iteration
#endif

        ++statisticNbIterations;
    }

    if(verbose) std::cout << statistics("false", initialError, (newError-goal));
    return 1;
}
#pragma endregion

#pragma region Error Orchestrator
double ParallelLM::computeError(GpuOptimizationData& data, std::vector<Eigen::Matrix3d> homographies, double* d_overrideHomographies)
{
    double lambda = 0.01;
    #ifdef CUDA_LM_ERROR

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
    size_t sharedMemSize = data.nbImages * 9 * sizeof(double);

    computeErrorKernel<<<blocks, threadsPerBlock, sharedMemSize>>>(
        data.d_pointsX, data.d_pointsY, data.d_homographies, 
        data.d_partialErrors, data.nbImages, data.nbPoints, lambda
    );

    // Check for launch errors
    GPU_ERRCHK(cudaPeekAtLastError());
    GPU_ERRCHK(cudaDeviceSynchronize());

    thrust::device_ptr<double> ptr(data.d_partialErrors);
    double totalError = thrust::reduce(ptr, ptr + data.nbPoints);

    return totalError;
    #else
    double error = 0;
    Eigen::Vector3d pt;
    for(unsigned int i=0; i<correspondences[0].rows(); ++i){
        double y_avg = 0.0;
        double x_avg = 0.0;
        for(unsigned int j=0; j<nbImages; j++){
            Eigen::Vector3d tmp = correspondences[j].row(i).transpose();
            Eigen::Vector3d pt = homographies[j] * tmp;
            pt /= pt(2);
            x_avg += pt(0);
            y_avg += pt(1);
        }
    
        x_avg /= (double)nbImages;
        y_avg /= (double)nbImages;

        // error = sum of the difference with the average
        for(unsigned int j=0; j<nbImages; j++)
        {
            Eigen::Vector3d tmp = correspondences[j].row(i).transpose();
            Eigen::Vector3d pt = homographies[j] * tmp;
            pt /= pt(2);
            double dx = x_avg - pt(0);
            double dy = y_avg - pt(1);
            error += lambda * dx * dx + dy * dy;
        }
    }
    return error;
    #endif
}
#pragma endregion

#pragma region Jacobian/Hessian Orchestrator
void ParallelLM::computeJtJAndGradientGPU(const Eigen::VectorXd &params, Eigen::MatrixXd &JtJ, Eigen::VectorXd &Jtr)
{
    ++statisticNbJacobianComputations;
    double lambda = 0.01;
    
    int pointThreadsPerBlock = 256;
    gpuData.allocateJacobianBuffers(nbImages, gpuData.nbPoints, pointThreadsPerBlock);
    
    // Upload params
    cudaMemcpy(gpuData.d_params, params.data(), params.size() * sizeof(double), cudaMemcpyHostToDevice);
    
    // 1. Compute Base Homographies
    computeHomographiesGPUDevice(gpuData.d_params, gpuData.d_baseHoms);
    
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
            double delta = std::max(std::min(std::fabs(params[paramIdx])*1.0e-4,1.0e-6),1.0e-13);
            
            // Prepare perturbed params for this stream
            cudaMemcpyAsync(gpuData.d_perturbedParams_batch[b], gpuData.d_params, 
                           params.size() * sizeof(double), cudaMemcpyDeviceToDevice, streams[b]);
            
            double perturbedVal = params[paramIdx] + delta;
            cudaMemcpyAsync(gpuData.d_perturbedParams_batch[b] + paramIdx, &perturbedVal, 
                           sizeof(double), cudaMemcpyHostToDevice, streams[b]);
            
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
                gpuData.d_JacobianT,
                nbImages, gpuData.nbPoints, paramIdx, delta, lambda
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

#pragma region Homographies Orchestrator
// GPU-accelerated homography computation (downloads to host -> Wrapper for computeHomographiesGPUDevice)
void ParallelLM::computeHomographiesGPU(const Eigen::VectorXd &x, std::vector<Eigen::Matrix3d> &H)
{
    double* d_params;
    cudaMalloc(&d_params, x.size() * sizeof(double));
    cudaMemcpy(d_params, x.data(), x.size() * sizeof(double), cudaMemcpyHostToDevice);
    
    // Allocate space for homographies on GPU
    double* d_homographies;
    cudaMalloc(&d_homographies, nbImages * 9 * sizeof(double));
    
    // Use GPU-only version
    computeHomographiesGPUDevice(d_params, d_homographies);
    
    // Copy results back
    std::vector<double> h_homographies(nbImages * 9);
    cudaMemcpy(h_homographies.data(), d_homographies, nbImages * 9 * sizeof(double), cudaMemcpyDeviceToHost);
    
    // Convert to Eigen matrices (stored in row-major on GPU, convert to Eigen format)
    if(H.size() != nbImages) {
        H.clear();
        H.resize(nbImages);
    }
    
    for(int i = 0; i < nbImages; i++) {
        Eigen::Map<Eigen::Matrix3d> H_map(&h_homographies[i * 9], 3, 3);
        H[i] = H_map;
    }
    
    // Cleanup
    cudaFree(d_params);
    cudaFree(d_homographies);
}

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
#pragma endregion

#pragma region GPU Solver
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

#pragma region Stats
std::string ParallelLM::statistics(const std::string &convergence, const double &initErr, const double &finalErr)const
{
  std::ostringstream stat;
  stat << "    convergence reached  : " << convergence << std::endl
       << "    iterations           : " << statisticNbIterations << std::endl
       << "    inner iterations     : " << statisticsNbInnerIterations << std::endl
       << "    jacobian computation : " << statisticNbJacobianComputations << std::endl
       << "    initial error        : " << initErr << std::endl
       << "    final error          : " << finalErr << std::endl;
 
  return stat.str();
}
#pragma endregion