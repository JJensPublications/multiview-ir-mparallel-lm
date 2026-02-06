#include "ParallelLM.h"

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

#pragma region Destructor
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