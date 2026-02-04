#include "ParallelLM.h"

#include <string.h>
#include <thrust/device_ptr.h>
#include <thrust/reduce.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

#include "../common/utils_cuda.h"

#pragma region Tests
/*__global__
void print_hello()
{
    printf("hello from kernel!\n");
}

void ParallelLM::test()
{
    print_hello<<<1, 1>>>();
    GPU_ERRCHK( cudaPeekAtLastError() );

    GPU_ERRCHK( cudaDeviceSynchronize() );
}*/
#pragma endregion

ParallelLM::ParallelLM( const std::vector<Eigen::MatrixXd> &PointCorresp,
                        const Eigen::VectorXd imageWidths, const Eigen::VectorXd imageHeights,
                        const unsigned int referenceImageId)
                        :   correspondences(PointCorresp),
                            imageWidth(imageWidths),
                            imageHeight(imageHeights),
                            referenceImage(referenceImageId), 
                            nbImages(correspondences.size()){}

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

void GpuOptimizationData::uploadMetadata(const Eigen::VectorXd& widths, const Eigen::VectorXd& heights) {
    cudaMalloc(&d_widths, widths.size() * sizeof(double));
    cudaMalloc(&d_heights, heights.size() * sizeof(double));
    cudaMemcpy(d_widths, widths.data(), widths.size() * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_heights, heights.data(), heights.size() * sizeof(double), cudaMemcpyHostToDevice);
}

void GpuOptimizationData::initSolverMemory(int pCount) {
    nbParams = pCount;
    cudaMalloc(&d_params, nbParams * sizeof(double));
    cudaMalloc(&d_Hessian, nbParams * nbParams * sizeof(double));
    cudaMalloc(&d_Gradient, nbParams * sizeof(double));
}
void GpuOptimizationData::updateParams(const Eigen::VectorXd& h_params) {
    cudaMemcpy(d_params, h_params.data(), nbParams * sizeof(double), cudaMemcpyHostToDevice);
}

GpuOptimizationData::~GpuOptimizationData() {
    if(d_pointsX) cudaFree(d_pointsX);
    if(d_pointsY) cudaFree(d_pointsY);
    if(d_partialErrors) cudaFree(d_partialErrors);
    if(d_params) cudaFree(d_params);
    if(d_widths) cudaFree(d_widths);
    if(d_heights) cudaFree(d_heights);
    if(d_Hessian) cudaFree(d_Hessian);
    if(d_Gradient) cudaFree(d_Gradient);
}

#pragma region ErrorKernel

/* Potential base to reduce differently
__device__ double blockReduceSum(double val) {
    static __shared__ double shared[32]; // Shared mem for the 32 partial sums
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    // 1. Warp-level reduction
    cg::thread_block_tile<32> tile = cg::tiled_partition<32>(cg::this_thread_block());
    double sum = cg::reduce(tile, val, cg::plus<double>());

    // 2. Save the sum from each warp to shared memory
    if (lane == 0) shared[wid] = sum;

    __syncthreads(); // Wait for all partial sums

    // 3. Final warp reduction (assuming block size <= 1024, max 32 warps)
    sum = (threadIdx.x < blockDim.x / 32.0) ? shared[lane] : 0.0;
    
    if (wid == 0) {
        sum = cg::reduce(tile, sum, cg::plus<double>());
    }

    return sum;
}*/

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
    // Cooperative loading of H into shared memory
    for (int t = threadIdx.x; t < nbImages * 9; t += blockDim.x) {
        s_homs[t] = homographies[t];
    }
    __syncthreads();

    // Each thread handles one correspondence point 'i'
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nbPoints) return;

    double x_sum = 0.0;
    double y_sum = 0.0;

    // Offset to the start of this point's data
    int pointOffset = i * nbImages;

    // Image pass 1: Transform points and calculate averages
    for (int j = 0; j < nbImages; ++j) {
        double x = pointsX[pointOffset + j];
        double y = pointsY[pointOffset + j];
        
        // Homography matrix H for image j (stored Column-Major)
        // [H0 H1 H2]
        // [H3 H4 H5]
        // [H6 H7 H8]
        const double* H = &s_homs[j * 9];
        
        // Replaces homographies[j] * tmp
        // z is always 1
        double wz = H[6]*x + H[7]*y + H[8];
        double wx = (H[0]*x + H[1]*y + H[2]) / wz; // Note: Eigen indices
        double wy = (H[3]*x + H[4]*y + H[5]) / wz;

        x_sum += wx;
        y_sum += wy;
    }

    double x_avg = x_sum / (double)nbImages;
    double y_avg = y_sum / (double)nbImages;

    // Pass 2: Calculate squared differences
    // TODO repeating this calculation. Might want to store or smth
    double point_error = 0.0;
    for (int j = 0; j < nbImages; ++j) {
        double x = pointsX[pointOffset + j];
        double y = pointsY[pointOffset + j];
        
        const double* H = &s_homs[j * 9];

        double wz = H[6]*x + H[7]*y + H[8];
        double wx = (H[0]*x + H[1]*y + H[2]) / wz;
        double wy = (H[3]*x + H[4]*y + H[5]) / wz;

        double dx = x_avg - wx;
        double dy = y_avg - wy;
        point_error += (lambda * dx * dx) + (dy * dy);
    }

    // TODO maybe reduce here?
    partialErrors[i] = point_error;
}
#pragma endregion

#pragma region HomographyKernels
// Simple 3x3 Matrix Multiplication C = A * B
__device__ void mmul(const double* A, const double* B, double* C) {
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double sum = 0.0;
            for (int k = 0; k < 3; k++) sum += A[i * 3 + k] * B[k * 3 + j];
            C[i * 3 + j] = sum;
        }
    }
}

// Port of your eulerAngle function (Y-Z-X order)
__device__ void buildRotation(double rx, double ry, double rz, double* R) {
    // Precompute sin/cos
    double cx = cos(rx), sx = sin(rx);
    double cy = cos(ry), sy = sin(ry);
    double cz = cos(rz), sz = sin(rz);

    // Rx (Row-major: 1, 0, 0; 0, cx, -sx; 0, sx, cx)
    double Rx[9] = {1,0,0, 0,cx,-sx, 0,sx,cx};
    // Ry (Row-major: cy, 0, sy; 0, 1, 0; -sy, 0, cy)
    double Ry[9] = {cy,0,sy, 0,1,0, -sy,0,cy};
    // Rz (Row-major: cz, -sz, 0; sz, cz, 0; 0, 0, 1)
    double Rz[9] = {cz,-sz,0, sz,cz,0, 0,0,1};

    // R = Rx * Rz * Ry
    double temp[9];
    mmul(Rx, Rz, temp);
    mmul(temp, Ry, R);
}

// THE CORE LOGIC: Converts 4 params -> 3x3 Homography
__device__ void computeHomographyForImage(
    const double* params4, 
    int imgIdx, 
    int refIdx,
    const double* widths, 
    const double* heights, 
    double* H_out) 
{
    double w = widths[imgIdx];
    double h = heights[imgIdx];
    double w_ref = widths[refIdx];
    double h_ref = heights[refIdx];

    double f = sqrt(w*w + h*h);
    double Kinv[9] = {1.0/f, 0, 0,  0, 1.0/f, 0,  0, 0, 1};

    // CPU Logic: if(i != referenceImage) apply alpha, else use Koriginal
    double alpha = (imgIdx == refIdx) ? 0.0 : params4[3];
    double f_new = f * pow(3.0, alpha); 
    double Knew[9] = {f_new, 0, 0,  0, f_new, 0,  0, 0, 1};

    // CPU Logic: if(i == referenceImage) Rx is forced to 0.0
    double rx = (imgIdx == refIdx) ? 0.0 : params4[0];
    double ry = params4[1];
    double rz = params4[2];

    double R[9];
    buildRotation(rx, ry, rz, R);

    // Translations (Note: Keep your specific X/Y swap if that's what your CPU Hcenter does)
    double Hcenter[9] = {1,0,-h/2.0, 0,1,-w/2.0, 0,0,1};
    double HoutInv[9] = {1,0,h_ref/2.0, 0,1,w_ref/2.0, 0,0,1};

    double T1[9], T2[9], T3[9];
    mmul(Kinv, Hcenter, T1);
    mmul(R, T1, T2);
    mmul(Knew, T2, T3);
    mmul(HoutInv, T3, H_out);
}
#pragma endregion

#pragma region HessianKernels
// Helper to apply homography
__device__ double2 applyH(const double* h, double px, double py) {
    double x = h[0]*px + h[1]*py + h[2];
    double y = h[3]*px + h[4]*py + h[5];
    double w = h[6]*px + h[7]*py + h[8];
    return make_double2(x/w, y/w);
}

// Computes residual for a specific point in one image vs the reference image
__device__ double computeResidual(
    const double* d_params, 
    int imgIdx, int refIdx, 
    const double* widths, const double* heights,
    double px, double py, double ref_y_trans,
    int overrideParamIdx = -1, double overrideVal = 0.0) 
{
    // 1. Prepare Parameters (Size 4)
    double p[4];
    
    // Logic: If imgIdx is reference, params are all 0.0 (Identity/Fixed)
    int startParam = imgIdx * 4;
    
    for(int i=0; i<4; ++i) {
        int global_idx = startParam + i;
        p[i] = (global_idx == overrideParamIdx) ? overrideVal : d_params[global_idx];
    }

    // 2. Build Homography on the fly
    double H[9];
    computeHomographyForImage(p, imgIdx, refIdx, widths, heights, H);

    // 3. Apply
    double2 p_trans = applyH(H, px, py);
    return p_trans.y - ref_y_trans;
}

__global__ void accumulateHessianKernel(
    const double* d_pointsX, const double* d_pointsY,
    double* d_Hessian, double* d_Gradient, const double* d_params,
    const double* d_widths, const double* d_heights,
    int nbPoints, int nbImages, int nbParams, int refIdx, double lambda)
{
    // We use a local buffer for points to avoid re-calculating H for the base error
    extern __shared__ double s_mem[]; 
    double* local_ptsX = &s_mem[threadIdx.x * nbImages * 2];
    double* local_ptsY = &local_ptsX[nbImages];

    // Each thread handles one correspondence point across all images
    int ptIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ptIdx >= nbPoints) return;

    double avgX = 0, avgY = 0;
    for (int i = 0; i < nbImages; ++i) {
        double H[9];
        // Use the actual parameters for each image
        computeHomographyForImage(&d_params[i * 4], i, refIdx, d_widths, d_heights, H);
        
        double2 p = applyH(H, d_pointsX[ptIdx * nbImages + i], d_pointsY[ptIdx * nbImages + i]);
        local_ptsX[i] = p.x;
        local_ptsY[i] = p.y;
        avgX += p.x;
        avgY += p.y;
    }
    avgX /= (double)nbImages;
    avgY /= (double)nbImages;

    const double delta = 1e-6;
    const double sqrtLambda = sqrt(lambda);

    // 2. Iterate through each image to compute its Jacobian contribution
    for (int imgIdx = 0; imgIdx < nbImages; ++imgIdx) {
        int startParam = imgIdx * 4;
        
        // Base residuals for this image/point pair
        double rx = sqrtLambda * (avgX - local_ptsX[imgIdx]);
        double ry = (avgY - local_ptsY[imgIdx]);

        double Jx[4] = {0, 0, 0, 0};
        double Jy[4] = {0, 0, 0, 0};

        for (int k = 0; k < 4; ++k) {
            // CPU Logic: Skip Rx (0) and Alpha (3) for the reference image
            if (imgIdx == refIdx && (k == 0 || k == 3)) continue;

            // Perturb parameter
            double p_perturbed[4];
            for(int p_i=0; p_i<4; ++p_i) p_perturbed[p_i] = d_params[startParam + p_i];
            p_perturbed[k] += delta;

            double H_p[9];
            computeHomographyForImage(p_perturbed, imgIdx, refIdx, d_widths, d_heights, H_p);
            double2 p_delta = applyH(H_p, d_pointsX[ptIdx * nbImages + imgIdx], d_pointsY[ptIdx * nbImages + imgIdx]);

            // Compute how the average shifts when this one point moves
            double avgX_new = avgX + (p_delta.x - local_ptsX[imgIdx]) / (double)nbImages;
            double avgY_new = avgY + (p_delta.y - local_ptsY[imgIdx]) / (double)nbImages;

            // New residuals
            double rx_delta = sqrtLambda * (avgX_new - p_delta.x);
            double ry_delta = (avgY_new - p_delta.y);

            // Jacobian (Finite Difference)
            Jx[k] = (rx_delta - rx) / delta;
            Jy[k] = (ry_delta - ry) / delta;
        }

        // 3. Accumulate Gradient and Hessian
        for (int k = 0; k < 4; ++k) {
            int row = startParam + k;
            if (Jx[k] == 0.0 && Jy[k] == 0.0) continue;

            // Gradient: - (Jx*rx + Jy*ry)
            atomicAdd(&d_Gradient[row], -(Jx[k] * rx + Jy[k] * ry));

            for (int m = 0; m < 4; ++m) {
                int col = startParam + m;
                if (Jx[m] == 0.0 && Jy[m] == 0.0) continue;

                // Hessian: Jx_k * Jx_m + Jy_k * Jy_m
                double val = (Jx[k] * Jx[m]) + (Jy[k] * Jy[m]);
                atomicAdd(&d_Hessian[row * nbParams + col], val);
            }
        }
    }
}

#pragma endregion

#pragma region Host

int ParallelLM::minimize(Eigen::VectorXd &params, const double &goal, const unsigned int nbMaxIteration, const bool statVerbose)
{
    verbose = statVerbose;
    statisticNbIterations = statisticNbJacobianComputations = statisticsNbInnerIterations = 0;

    // Upload to/Prepare GPUMem
    gpuData.uploadCorrespondences(correspondences);
    gpuData.uploadMetadata(imageWidth, imageHeight);
    gpuData.initSolverMemory(params.size());

    // TODO potentially: homographies on GPU. For now: CPU.
    // Init Error
    std::vector<Eigen::Matrix3d> homographies(nbImages);
    computeHomographies(params,homographies);
    double rawError = computeError(gpuData, homographies);
    double initialError = rawError - goal;

    Eigen::MatrixXd jacobi(1,params.size());
    computeJacobi(params, jacobi);

    // TODO2 This seems... odd - we need to do N later again. Maybe parallel?
    Eigen::MatrixXd N(jacobi.transpose()*jacobi);
    double average = 0.0;
    for(unsigned int i=0; i<N.rows(); ++i)
        average += N(i,i);
    double lambda = 1.0e-3 * average/(double)N.rows();

    double newError = 0;
    std::cout << "InitError: " << rawError  << std::endl;
    for(unsigned int iter=0; iter<nbMaxIteration; ++iter)
    {
        if (iter % 1000 == 0)
        {
            std::cout << "Iter: " << iter << "/" << nbMaxIteration << std::endl;
            std::cout << "NewError: " << newError  << std::endl;
        }

        // Error (and jacobi if needed)
        if (iter > 0) {
            computeHomographies(params,homographies);
            rawError = computeError(gpuData, homographies);
        }
        double epsilon = goal - rawError;

        Eigen::MatrixXd Hessian(params.size(), params.size());
        Eigen::VectorXd gradient(params.size());
        computeNormalEquations(params, Hessian, gradient, gpuData);

        // iteration to update lambda if not adapted
        unsigned int counter = 0;
        bool accepted = false; // true if an iteration makes improvement
        do{
            /// Augment Diagonal (Levenberg-Marquardt)
            Eigen::MatrixXd H_aug = Hessian;
            for(int i=0; i<Hessian.rows(); ++i) H_aug(i,i) += lambda;

            // Solve H * delta = g
            // Using LDLT because H is Symmetric Positive Definite
            Eigen::VectorXd delta = H_aug.ldlt().solve(gradient);
            std::cout << "Delta:\n" << delta  << std::endl;

            // update parameters
            Eigen::VectorXd newParams(params + delta);

            // compute new error vector
            std::vector<Eigen::Matrix3d> newHomographies(nbImages);
            computeHomographies(newParams,newHomographies);
            newError = computeError(gpuData, newHomographies);
            double epsilon2 = goal-newError;

            // compare error
            if(epsilon2 * epsilon2 < epsilon * epsilon) // if better
            {
                lambda /= 10.0;
                params = newParams;
                accepted = true;
            }else
            {
                lambda *= 10.0;
                accepted = false;
                // TODO track this better
            }
            return 1;

            // counter
            ++counter;
            if(counter > 100){
                if(verbose) std::cout << statistics("true", initialError, (rawError-goal));
                return 1;
            }
            ++statisticsNbInnerIterations;

        }while(accepted == false); // end of an iteration

        ++statisticNbIterations;
    }

    if(verbose) std::cout << statistics("false", initialError, (newError-goal));

    return 1;
}

double ParallelLM::computeError(GpuOptimizationData& data, std::vector<Eigen::Matrix3d> homographies)
{
    double lambda = 0.01;
    #ifdef CUDA_LM_ERROR

    // Prepare data
    std::vector<double> h_homs;
    for(const auto& H : homographies) {
        Eigen::Matrix3d H_col = H.transpose();
        for(int i=0; i<9; ++i) h_homs.push_back(H_col.data()[i]);
    }

    double* d_homs;
    cudaMalloc(&d_homs, h_homs.size() * sizeof(double));
    cudaMemcpy(d_homs, h_homs.data(), h_homs.size() * sizeof(double), cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocks = (data.nbPoints + threadsPerBlock - 1) / threadsPerBlock;
    size_t sharedMemSize = data.nbImages * 9 * sizeof(double);

    computeErrorKernel<<<blocks, threadsPerBlock, sharedMemSize>>>(
        data.d_pointsX, data.d_pointsY, d_homs, 
        data.d_partialErrors, data.nbImages, data.nbPoints, lambda
    );

    // Check for launch errors
    GPU_ERRCHK(cudaPeekAtLastError());
    GPU_ERRCHK(cudaDeviceSynchronize());

    // TODO mayben not reducec like this
    thrust::device_ptr<double> ptr(data.d_partialErrors);
    double totalError = thrust::reduce(ptr, ptr + data.nbPoints);

    cudaFree(d_homs); // Free the small homography buffer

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

void ParallelLM::computeNormalEquations(const Eigen::VectorXd &params, Eigen::MatrixXd &H, Eigen::VectorXd &g, GpuOptimizationData gpuData) {
    int P = params.size();
    double lambda = 0.01; // Matches your CPU error function

    gpuData.updateParams(params);
    cudaMemset(gpuData.d_Hessian, 0, P * P * sizeof(double));
    cudaMemset(gpuData.d_Gradient, 0, P * sizeof(double));

    // Each thread needs: (nbImages * sizeof(double) * 2)
    int threadsPerBlock = 128; // Reduced slightly to ensure shared mem fits
    size_t sharedMemSize = threadsPerBlock * gpuData.nbImages * 2 * sizeof(double);

    // Safety check: Most GPUs have 48KB of shared memory available by default
    // If sharedMemSize > 48000, you must reduce threadsPerBlock
    if (sharedMemSize > 48000) {
        threadsPerBlock = 48000 / (gpuData.nbImages * 2 * sizeof(double));
    }

    int blocks = (gpuData.nbPoints + threadsPerBlock - 1) / threadsPerBlock;
    
    accumulateHessianKernel<<<blocks, threadsPerBlock, sharedMemSize>>>(
        gpuData.d_pointsX, gpuData.d_pointsY,
        gpuData.d_Hessian, gpuData.d_Gradient, gpuData.d_params,
        gpuData.d_widths, gpuData.d_heights,
        gpuData.nbPoints, gpuData.nbImages, gpuData.nbParams, 
        referenceImage, lambda);
    
    cudaDeviceSynchronize(); // Ensure kernel finished before copy
    
    // Note: If d_Hessian was allocated as Column-Major (default for Eigen),
    // the copy back will fill H correctly.
    cudaMemcpy(H.data(), gpuData.d_Hessian, P * P * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(g.data(), gpuData.d_Gradient, P * sizeof(double), cudaMemcpyDeviceToHost);
}

// Note: This isn't optimized whatsoever.
void ParallelLM::computeJacobi(const Eigen::VectorXd &params, Eigen::MatrixXd &jacobi)
{
    // statistic
    ++statisticNbJacobianComputations;

    // Jacobian computation
    Eigen::VectorXd tempParams(params);

    std::vector<Eigen::Matrix3d> leHomographies(nbImages);
    computeHomographies(params, leHomographies);
    double Xcurrent = computeError(gpuData, leHomographies);

    // can be computed column per column
    for(unsigned int j=0; j<params.size(); ++j)
    {
        double delta = std::max(std::min(std::fabs(params[j])*1.0e-4,1.0e-6),1.0e-13); // cf multiple view geometry, 2nd ed., page 602

        tempParams = params;
        tempParams[j] += delta;                  // P'[j] = P[j] + delta
        
        std::vector<Eigen::Matrix3d> leDifferentHomographies(nbImages);
        computeHomographies(tempParams, leDifferentHomographies);
        double Xtmp = computeError(gpuData, leDifferentHomographies);// f(P')

        Xtmp = (Xtmp - Xcurrent) / delta;  // for every line i : dX_i/da_j

        jacobi.col(j)[0] = Xtmp;
    }
}
#pragma endregion

#pragma region Homographies
// CPU for now, GPU later?
void ParallelLM::computeHomographies(const Eigen::VectorXd &x, std::vector<Eigen::Matrix3d> &H) const
{
  // compute the internal parameters and rotation matrices
  std::vector<Eigen::Matrix3d> Koriginal(nbImages);
  std::vector<Eigen::Matrix3d> Knew(nbImages);
  std::vector<Eigen::Matrix3d> R(nbImages);
  computeKR(x,Koriginal,Knew,R);

  // compute the centering homography
  std::vector<Eigen::Matrix3d> Hcenter(nbImages);    
  for(unsigned int i=0; i<nbImages; ++i){ 
    // Hcenter
    Hcenter[i].setIdentity();
    Hcenter[i](0,2) = -imageHeight[i] / 2.0;
    Hcenter[i](1,2) = -imageWidth[i]/ 2.0;
    ////  Hcenter[i](0,2) = -imageWidth[i] / 2.0;
    ////  Hcenter[i](1,2) = -imageHeight[i]/ 2.0;
  }
    
  // compute the reverse centering homography
  Eigen::Matrix3d HoutInv;    
  HoutInv.setIdentity();
  HoutInv(0,2) = imageHeight[referenceImage]  / 2.0;
  HoutInv(1,2) = imageWidth[referenceImage] / 2.0;
  ////HoutInv(0,2) = imageWidth[referenceImage]  / 2.0;
  ////HoutInv(1,2) = imageHeight[referenceImage] / 2.0;

  // compute the homographies
  Eigen::Matrix3d Koriginal_inv;
  for(unsigned int i=0; i<nbImages; ++i){
    Koriginal_inv = Koriginal[i].inverse();
    H[i] = HoutInv * Knew[i] * R[i] * Koriginal_inv * Hcenter[i];
  }
}

void ParallelLM::computeKR(const Eigen::VectorXd &x, 
                               std::vector<Eigen::Matrix3d> &Koriginal,
                               std::vector<Eigen::Matrix3d> &Knew,
                               std::vector<Eigen::Matrix3d> &R) const
{
  // extract the data from vector x
  std::vector<double> Rx(nbImages);
  std::vector<double> Ry(nbImages);
  std::vector<double> Rz(nbImages);
  std::vector<double> alpha(nbImages);
  readData(x,Rx,Ry,Rz,alpha);

  // build the internal parameters
  for(unsigned int i=0; i<nbImages; ++i){ 
    // Koriginal
    Koriginal[i].setIdentity();
    Koriginal[i](0,0) = Koriginal[i](1,1) = sqrt(pow(imageWidth[i],2) + pow(imageHeight[i],2));

    // Knew
    Knew[i] = Koriginal[i];
    if(i != referenceImage) Knew[i](0,0) = Knew[i](1,1) = Koriginal[i](0,0) * pow(3.0,alpha[i]);
  }

  // build the rotation matrices
  for(unsigned int i=0; i<nbImages;i++){ 
    if(i != referenceImage) R[i] = eulerAngle(Rx[i], Ry[i], Rz[i]);
    else R[i] = eulerAngle(0.0, Ry[i], Rz[i]);
  }
}

Eigen::Matrix3d ParallelLM::eulerAngle(const double &x, const double &y, const double &z) const 
{
  // x
  Eigen::Matrix3d Rx;
  Rx.setIdentity();
  Rx(1,1) =  Rx(2,2) = cos(x);
  Rx(1,2) = -sin(x);
  Rx(2,1) = -Rx(1,2);

  // y
  Eigen::Matrix3d Ry;
  Ry.setIdentity();
  Ry(0,0) =  Ry(2,2) = cos(y);
  Ry(0,2) =  sin(y);
  Ry(2,0) = -Ry(0,2);

  // z
  Eigen::Matrix3d Rz;
  Rz.setIdentity();
  Rz(0,0) = Rz(1,1) = cos(z);
  Rz(0,1) = -sin(z);
  Rz(1,0) = -Rz(0,1);

  // in the order Y-Z-X
  return Rx * Rz * Ry;
}

void ParallelLM::readData(const Eigen::VectorXd &x,
                                  std::vector<double> &Rx,
                                  std::vector<double> &Ry,
                                  std::vector<double> &Rz,
                                  std::vector<double> &alpha) const
{
  unsigned int index = 0;
  for(unsigned int i=0; i<nbImages; ++i){
    Rx[i]    = x[index++];
    Ry[i]    = x[index++];
    Rz[i]    = x[index++];
    alpha[i] = x[index++];    
  }
}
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

// Not doing this right now.
#pragma region Dynamic
/*
__global__
void orchestrateLM(double* uData, int uSize, const double* goalData, const int goalSize, unsigned int maxIter,
    double* J, double* initError,
    double* epsilon, double* epsilon2, double* newPrediction, double* d_delta_a, double* d_JTJ,
    unsigned int* statsIter, unsigned int* statsJacob, bool verbose)
{
    // Calc init error
    // TODO2 proper residual-kernel. Will need to check that this works with other calls to (where we aren't doing error(a)-X but the other way around)
    residual_kernel<<<1, 1>>>(uData, goalData, initError, goalSize, false); // Calculates InitError -> error(a)-X
    cudaDeviceSynchronize();

    // TODO3 proper jacobian-kernel -> SparseMatrix. Might need to change memory layout etc
    jacobian_kernel<<<1,1>>>(uData, J, uSize, goalSize);
    (*statsJacob)++;

    // TODO1 lamda.

    unsigned int counter = 0;
    bool accepted = false;
    for(unsigned int iter=0; iter < maxIter; ++iter)
    {
        if (iter % 1000 == 0)
        {
            printf("Iter: %u/%u\n", iter, maxIter);
        }

        // TODO3 again: Proper threads and blocks
        jacobian_kernel<<<1,1>>>(uData, J, uSize, goalSize);
        cudaDeviceSynchronize();
        (*statsJacob)++;

        // epsilon
        residual_kernel<<<1,1>>>(uData, goalData, epsilon, goalSize);
        
        unsigned int counter = 0;
        bool accepted = false;
        //This could *TECHNICALLY* be parallelized BUT that might then create other problems.
        do {
            // TODO solver

            for(int i=0; i<uSize; i++) newPrediction[i] = uData[i] + delta_a[i]; // TODO kernel?


            residual_kernel<<<1,1>>>(newPrediction, goalData, epsilon2, goalSize);
            
            // Did we improve?
            if (epsilon2 < epsilon) {
                lambda /= 10.0;
                for(int i=0; i<uSize; i++) uData[i] = newPrediction[i];         // Success: accept the move // TODO kernel?
                accepted = true;
            } else {
                lambda *= 10.0; // Failure: increase damping
                accepted = false;
            }

            ++counter;
            if(counter > 100){
                // TODO4 stats print
                //if(verbose) std::cout << statistics("true",initialError,(error(a)-X));
                return;
            }
        } while(!accepted);

        (*statsIter)++;
        // TODO4 stats print
    }
}

int ParallelLM::minimize(Eigen::VectorXd &unknown, const Eigen::VectorXd &goal, const unsigned int nbMaxIteration, const bool statVerbose)
{
    verbose = statVerbose;
    statisticNbIterations = statisticNbJacobianComputations = 0;

    // Prepare data for kernels
    double* uData = unknown.data();
    int uSize = static_cast<int>(unknown.size());
    double* d_unknown;
    cudaMalloc(&d_unknown, uSize * sizeof(double));
    cudaMemcpy(d_unknown, uData, uSize * sizeof(double), cudaMemcpyHostToDevice);
    // TODO check if this (goal) can be optimized.
    const double* goalData = goal.data();
    const int goalSize = static_cast<int>(goal.size());
    double* d_goal;
    cudaMalloc(&d_goal, goalSize * sizeof(double));
    cudaMemcpy(d_goal, goalData, goalSize * sizeof(double), cudaMemcpyHostToDevice);
    // Statisticts
    unsigned int* devStatsIter;
    unsigned int* devStatsJacob; 
    cudaMalloc(&devStatsIter, sizeof(int));
    cudaMalloc(&devStatsJacob, sizeof(int));
    cudaMemset(devStatsIter, 0, sizeof(unsigned int));
    cudaMemset(devStatsJacob, 0, sizeof(unsigned int));

    // Jacobian Pre-Alloc
    double* d_J;
    int jSize = goalSize * uSize; // Rows * Cols
    cudaMalloc(&d_J, jSize * sizeof(double));
    // Also allocate a buffer for the error vector: error(a) - X
    double* d_error;
    cudaMalloc(&d_error, sizeof(double));

    //LM Iterations PreAlloc
    // Pre-allocate these on Host before calling orchestrateLM
    double *d_epsilon, *d_epsilon2, *d_a2, *d_delta_a, *d_JTJ;
    cudaMalloc(&d_epsilon, sizeof(double));
    cudaMalloc(&d_epsilon2, sizeof(double));
    cudaMalloc(&d_a2, uSize * sizeof(double));
    cudaMalloc(&d_delta_a, uSize * sizeof(double));
    cudaMalloc(&d_JTJ, uSize * uSize * sizeof(double));

    // Start orchestrator kernel
    orchestrateLM<<<1, 1>>>(uData, uSize, goalData, goalSize, nbMaxIteration,
        d_J, d_error,
        d_epsilon, d_epsilon2, d_a2, d_delta_a, d_JTJ,
        devStatsIter, devStatsJacob, verbose);

    cudaMemcpy(&statisticNbIterations, devStatsIter, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&statisticNbJacobianComputations, devStatsJacob, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    
    GPU_ERRCHK( cudaPeekAtLastError() );
    GPU_ERRCHK( cudaDeviceSynchronize() );

    GPU_ERRCHK( cudaFree(d_unknown) );
    GPU_ERRCHK( cudaFree(d_goal) );
    GPU_ERRCHK( cudaFree(devStatsIter) );
    GPU_ERRCHK( cudaFree(devStatsJacob) );

    log_msg("IterNum: {}", statisticNbIterations);
    log_msg("JacobNum: {}", statisticNbJacobianComputations);

    return 1;
}*/
#pragma endregion