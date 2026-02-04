#include "ParallelLM.h"

#include <string.h>
#include <cmath>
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
    
    // Allocate batched buffers (4 parallel streams)
    for(int i = 0; i < BATCH_SIZE; i++) {
        cudaMalloc(&d_perturbedParams_batch[i], nbImagesParam * 4 * sizeof(double));
        cudaMalloc(&d_perturbedHoms_batch[i], nbImagesParam * 9 * sizeof(double));
        cudaMalloc(&d_blockResults_batch[i], pointBlocks * sizeof(double));
    }
}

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
    
    // Free batched buffers
    for(int i = 0; i < BATCH_SIZE; i++) {
        if(d_perturbedParams_batch[i]) cudaFree(d_perturbedParams_batch[i]);
        if(d_perturbedHoms_batch[i]) cudaFree(d_perturbedHoms_batch[i]);
        if(d_blockResults_batch[i]) cudaFree(d_blockResults_batch[i]);
    }
}

#pragma region Kernels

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

// Compute error for a specific perturbation direction
// One block processes all points and sums the jacobian derivative
__global__
void jacobianColumnKernel(
    const double* __restrict__ pointsX,
    const double* __restrict__ pointsY,
    const double* __restrict__ baseParams,
    const double* __restrict__ baseHomographies,
    const double* __restrict__ perturbedHomographies,
    double* __restrict__ jacobianResult,  // Single value output (summed derivative)
    const double* __restrict__ imageWidths,
    const double* __restrict__ imageHeights,
    int nbImages,
    int nbPoints,
    int paramIndex,
    double delta,
    double lambda)
{
    extern __shared__ double s_data[];
    
    // Shared memory layout:
    // [baseHoms: nbImages*9] [perturbedHoms: nbImages*9] [derivSum: blockDim.x]
    double* s_baseHoms = s_data;
    double* s_perturbedHoms = s_data + nbImages * 9;
    double* s_derivSum = s_data + nbImages * 18;
    
    // Cooperative loading of homographies
    for(int t = threadIdx.x; t < nbImages * 9; t += blockDim.x) {
        s_baseHoms[t] = baseHomographies[t];
        s_perturbedHoms[t] = perturbedHomographies[t];
    }
    __syncthreads();
    
    // Each thread processes one point and accumulates the derivative
    int pointIdx = blockIdx.x * blockDim.x + threadIdx.x;
    double threadDerivSum = 0.0;
    
    if(pointIdx < nbPoints) {
        int pointOffset = pointIdx * nbImages;
        
        // Compute error with base parameters
        double baseError = 0.0;
        {
            double x_sum = 0.0, y_sum = 0.0;
            for(int j = 0; j < nbImages; j++) {
                double x = pointsX[pointOffset + j];
                double y = pointsY[pointOffset + j];
                const double* H = &s_baseHoms[j * 9];
                
                double wz = H[6]*x + H[7]*y + H[8];
                double wx = (H[0]*x + H[1]*y + H[2]) / wz;
                double wy = (H[3]*x + H[4]*y + H[5]) / wz;
                
                x_sum += wx;
                y_sum += wy;
            }
            
            double x_avg = x_sum / (double)nbImages;
            double y_avg = y_sum / (double)nbImages;
            
            for(int j = 0; j < nbImages; j++) {
                double x = pointsX[pointOffset + j];
                double y = pointsY[pointOffset + j];
                const double* H = &s_baseHoms[j * 9];
                
                double wz = H[6]*x + H[7]*y + H[8];
                double wx = (H[0]*x + H[1]*y + H[2]) / wz;
                double wy = (H[3]*x + H[4]*y + H[5]) / wz;
                
                double dx = x_avg - wx;
                double dy = y_avg - wy;
                baseError += lambda * dx * dx + dy * dy;  // Match MultiRectification.cpp error formula
            }
        }
        
        // Compute error with perturbed parameters
        double perturbedError = 0.0;
        {
            double x_sum = 0.0, y_sum = 0.0;
            for(int j = 0; j < nbImages; j++) {
                double x = pointsX[pointOffset + j];
                double y = pointsY[pointOffset + j];
                const double* H = &s_perturbedHoms[j * 9];
                
                double wz = H[6]*x + H[7]*y + H[8];
                double wx = (H[0]*x + H[1]*y + H[2]) / wz;
                double wy = (H[3]*x + H[4]*y + H[5]) / wz;
                
                x_sum += wx;
                y_sum += wy;
            }
            
            double x_avg = x_sum / (double)nbImages;
            double y_avg = y_sum / (double)nbImages;
            
            for(int j = 0; j < nbImages; j++) {
                double x = pointsX[pointOffset + j];
                double y = pointsY[pointOffset + j];
                const double* H = &s_perturbedHoms[j * 9];
                
                double wz = H[6]*x + H[7]*y + H[8];
                double wx = (H[0]*x + H[1]*y + H[2]) / wz;
                double wy = (H[3]*x + H[4]*y + H[5]) / wz;
                
                double dx = x_avg - wx;
                double dy = y_avg - wy;
                perturbedError += lambda * dx * dx + dy * dy;  // Match MultiRectification.cpp error formula
            }
        }
        
        // Compute derivative: (f(x+delta) - f(x)) / delta
        threadDerivSum = (perturbedError - baseError) / delta;
    }
    
    // Store in shared memory
    s_derivSum[threadIdx.x] = threadDerivSum;
    __syncthreads();
    
    // Reduce across block
    for(int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if(threadIdx.x < stride) {
            s_derivSum[threadIdx.x] += s_derivSum[threadIdx.x + stride];
        }
        __syncthreads();
    }
    
    // Thread 0 writes the final sum
    if(threadIdx.x == 0) {
        jacobianResult[blockIdx.x] = s_derivSum[0];
    }
}

#pragma endregion

#pragma region Host

int ParallelLM::minimize(Eigen::VectorXd &params, const double &goal, const unsigned int nbMaxIteration, const bool statVerbose)
{
    verbose = statVerbose;
    statisticNbIterations = statisticNbJacobianComputations = statisticsNbInnerIterations = 0;

    // Upload to GPUMem
    gpuData.uploadCorrespondences(correspondences);

    // === COMPUTE INITIAL HOMOGRAPHIES AND JACOBIAN ON GPU ===
    Eigen::MatrixXd jacobi(1,params.size());
    computeJacobiGPU(params, jacobi);
    
    // Compute error from the Jacobian computation (uses gpuData.d_baseHoms)
    std::vector<Eigen::Matrix3d> emptyHomographies;  // Will use d_homographies from GPU
    double rawError = computeError(gpuData, emptyHomographies);
    double initialError = rawError - goal;

    // Initial Jacobian comparison (optional debug)
    std::cout << "JacobiGPU:\n" << jacobi << std::endl;
    
    // Also compute CPU jacobian for comparison
    Eigen::MatrixXd jacobiCPU(1,params.size());
    computeJacobi(params, jacobiCPU);
    std::cout << "JacobiCPU:\n" << jacobiCPU << std::endl;
    
    // Print difference
    Eigen::MatrixXd diff = jacobi - jacobiCPU;
    std::cout << "Jacobi Difference (GPU - CPU):\n" << diff << std::endl;
    std::cout << "Jacobi Relative Error (max|diff|/|CPU|):\n";
    double maxRelError = 0.0;
    for(int i = 0; i < jacobiCPU.cols(); i++) {
        double cpuVal = jacobiCPU(0, i);
        double gpuVal = jacobi(0, i);
        if(cpuVal != 0) {
            double relErr = std::abs((gpuVal - cpuVal) / cpuVal);
            maxRelError = std::max(maxRelError, relErr);
        }
    }
    std::cout << "Max relative error: " << maxRelError << std::endl;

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

        // Jacobian computation happens ONCE per outer iteration, not per lambda adjustment
        if (iter > 0) {
            computeJacobiGPU(params, jacobi);
            rawError = computeError(gpuData, emptyHomographies);
        }
        double epsilon = goal - rawError;

        // iteration to update lambda if not adapted
        unsigned int counter = 0;
        bool accepted = false; // true if an iteration makes improvement
        do{
            // find delta using CURRENT jacobian
            // This jacobian stays constant during lambda adjustments
            Eigen::VectorXd delta(params.size());
            Eigen::MatrixXd Id(jacobi.transpose()*jacobi);
            Id.setIdentity();
            delta = (jacobi.transpose()*jacobi + lambda*Id).jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(jacobi.transpose()*epsilon);

            // update parameters
            Eigen::VectorXd newParams(params + delta);

            // Compute error ONLY - we do NOT recompute jacobian for lambda adjustment
            // Use d_perturbedParams as trial buffer (d_params stays as current accepted state)
            cudaMemcpy(gpuData.d_perturbedParams, newParams.data(), newParams.size() * sizeof(double), cudaMemcpyHostToDevice);
            computeHomographiesGPUDevice(gpuData.d_perturbedParams, gpuData.d_perturbedHoms);
            
            // Copy trial homographies to evaluation buffer
            cudaMemcpy(gpuData.d_baseHoms, gpuData.d_perturbedHoms, nbImages * 9 * sizeof(double), cudaMemcpyDeviceToDevice);
            newError = computeError(gpuData, emptyHomographies);
            double epsilon2 = goal - newError;

            // compare error
            if(epsilon2 * epsilon2 < epsilon * epsilon) // if better
            {
                lambda /= 10.0;
                // Accept: promote trial to current using fast D2D copy
                cudaMemcpy(gpuData.d_params, gpuData.d_perturbedParams, newParams.size() * sizeof(double), cudaMemcpyDeviceToDevice);
                params = newParams;
                accepted = true;
                // The jacobian will be recomputed at the start of next iteration
            }else
            {
                lambda *= 10.0;
                accepted = false;
            }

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

    // If homographies provided, upload them; otherwise use existing GPU homographies
    if(!homographies.empty()) {
        // If homographies buffer not allocated, allocate it
        if(!data.d_homographies) {
            cudaMalloc(&data.d_homographies, data.nbImages * 9 * sizeof(double));
        }
        
        std::vector<double> h_homs;
        for(const auto& H : homographies) {
            Eigen::Matrix3d H_col = H.transpose();
            for(int i=0; i<9; ++i) h_homs.push_back(H_col.data()[i]);
        }
        cudaMemcpy(data.d_homographies, h_homs.data(), h_homs.size() * sizeof(double), cudaMemcpyHostToDevice);
    } else {
        // Use homographies computed in computeJacobiGPU (stored in d_baseHoms)
        // Copy d_baseHoms to d_homographies for error computation
        if(!data.d_homographies) {
            cudaMalloc(&data.d_homographies, data.nbImages * 9 * sizeof(double));
        }
        cudaMemcpy(data.d_homographies, data.d_baseHoms, data.nbImages * 9 * sizeof(double), cudaMemcpyDeviceToDevice);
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

// GPU-accelerated Jacobian computation
void ParallelLM::computeJacobiGPU(const Eigen::VectorXd &params, Eigen::MatrixXd &jacobi)
{
    ++statisticNbJacobianComputations;
    
    double lambda = 0.01;
    
    // === ALLOCATE JACOBIAN BUFFERS ONCE ===
    int pointThreadsPerBlock = 256;
    gpuData.allocateJacobianBuffers(nbImages, gpuData.nbPoints, pointThreadsPerBlock);
    
    // === UPLOAD PARAMETERS ONCE ===
    cudaMemcpy(gpuData.d_params, params.data(), params.size() * sizeof(double), cudaMemcpyHostToDevice);
    
    // === COMPUTE BASE HOMOGRAPHIES ONCE ===
    int threadsPerBlock = 128;
    int blocks = (nbImages + threadsPerBlock - 1) / threadsPerBlock;
    
    // Prepare image dimensions if not already done
    if(!gpuData.d_imageWidths) {
        std::vector<double> widthsVec(nbImages), heightsVec(nbImages);
        for(int i = 0; i < nbImages; i++) {
            widthsVec[i] = imageWidth[i];
            heightsVec[i] = imageHeight[i];
        }
        gpuData.uploadImageDimensions(widthsVec, heightsVec);
    }
    
    // Compute base homographies on GPU
    computeHomographiesKernel<<<blocks, threadsPerBlock>>>(
        gpuData.d_params, gpuData.d_imageWidths, gpuData.d_imageHeights,
        gpuData.d_baseHoms, nbImages, referenceImage
    );
    GPU_ERRCHK(cudaPeekAtLastError());
    GPU_ERRCHK(cudaDeviceSynchronize());
    
    // === PROCESS EACH PARAMETER IN BATCHES ===
    size_t sharedMemSize = (nbImages * 18 + pointThreadsPerBlock) * sizeof(double);
    
    // Create local streams for batched processing
    cudaStream_t streams[gpuData.BATCH_SIZE];
    for(int i = 0; i < gpuData.BATCH_SIZE; i++) {
        cudaStreamCreate(&streams[i]);
    }
    
    for(unsigned int batchStart = 0; batchStart < params.size(); batchStart += gpuData.BATCH_SIZE)
    {
        int batchSize = std::min((unsigned int)gpuData.BATCH_SIZE, (unsigned int)(params.size() - batchStart));
        
        // === QUEUE ALL KERNELS FOR BATCH ===
        for(int b = 0; b < batchSize; b++) {
            unsigned int paramIdx = batchStart + b;
            double delta = std::max(std::min(std::fabs(params[paramIdx])*1.0e-4,1.0e-6),1.0e-13);
            
            // D2D copy of base params to batch buffer on stream b
            cudaMemcpyAsync(gpuData.d_perturbedParams_batch[b], gpuData.d_params, 
                           params.size() * sizeof(double), cudaMemcpyDeviceToDevice, streams[b]);
            GPU_ERRCHK(cudaPeekAtLastError());
            
            // Update only the perturbed parameter on stream b
            double perturbedVal = params[paramIdx] + delta;
            cudaMemcpyAsync(gpuData.d_perturbedParams_batch[b] + paramIdx, &perturbedVal, 
                           sizeof(double), cudaMemcpyHostToDevice, streams[b]);
            GPU_ERRCHK(cudaPeekAtLastError());
            
            // Compute perturbed homographies on stream b
            computeHomographiesKernel<<<blocks, threadsPerBlock, 0, streams[b]>>>(
                gpuData.d_perturbedParams_batch[b], gpuData.d_imageWidths, gpuData.d_imageHeights,
                gpuData.d_perturbedHoms_batch[b], nbImages, referenceImage
            );
            GPU_ERRCHK(cudaPeekAtLastError());
            
            // Compute jacobian column on stream b
            jacobianColumnKernel<<<gpuData.pointBlocks, pointThreadsPerBlock, sharedMemSize, streams[b]>>>(
                gpuData.d_pointsX, gpuData.d_pointsY,
                gpuData.d_params, gpuData.d_baseHoms, gpuData.d_perturbedHoms_batch[b],
                gpuData.d_blockResults_batch[b],
                gpuData.d_imageWidths, gpuData.d_imageHeights,
                nbImages, gpuData.nbPoints, paramIdx, delta, lambda
            );
            GPU_ERRCHK(cudaPeekAtLastError());
        }
        
        // === SYNC ALL STREAMS IN BATCH ===
        for(int b = 0; b < batchSize; b++) {
            cudaStreamSynchronize(streams[b]);
        }
        
        // === COLLECT RESULTS FROM BATCH ===
        for(int b = 0; b < batchSize; b++) {
            unsigned int paramIdx = batchStart + b;
            
            // Copy result back from stream b
            std::vector<double> h_blockResults(gpuData.pointBlocks);
            cudaMemcpy(h_blockResults.data(), gpuData.d_blockResults_batch[b], 
                      gpuData.pointBlocks * sizeof(double), cudaMemcpyDeviceToHost);
            
            // Sum all block results to get the final jacobian derivative
            double sum = 0.0;
            for(double val : h_blockResults) {
                sum += val;
            }
            
            // Store jacobian column value
            jacobi.col(paramIdx)[0] = sum;
        }
    }
    
    // Clean up streams
    for(int i = 0; i < gpuData.BATCH_SIZE; i++) {
        cudaStreamDestroy(streams[i]);
    }
    
    // Note: DON'T free here - buffers stay resident in gpuData for next iteration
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

// GPU-accelerated homography computation (downloads to host)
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