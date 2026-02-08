#ifndef ParallelLM_h
#define ParallelLM_h

#define CUDA_LM_HOMOGRAPHIES    // Can be turned on independently
#define CUDA_LM_JACOBI          // Can only be turned on if CUDA_LM_HOMOGRAPHIES is on, as it relies on the GPU homography computation
#define CUDA_LM_SOLVE           // Can only be turned on if CUDA_LM_JACOBI and CUDA_LM_HOMOGRAPHIES are on, as it relies on the GPU Jacobian computation

#pragma once
#include <Eigen/Dense>

#ifdef CUDA_LM_SOLVE
#include <cusolverDn.h>
#endif

#ifdef CUDA_LM_SOLVE
#define CUSOLVER_CHECK(call) \
    do { \
        cusolverStatus_t err = call; \
        if (err != CUSOLVER_STATUS_SUCCESS) { \
            printf("CUSOLVER error at %s:%d\n", __FILE__, __LINE__); \
        } \
    } while (0)
#endif

struct GpuOptimizationData {
    const std::vector<Eigen::MatrixXd> stored_correspondences;
    
    // Point data (resident throughout optimization)
    double *d_pointsX = nullptr;
    double *d_pointsY = nullptr;
    double *d_totalError = nullptr;    // Scalar for reduced error
    
    // Homographies (computed and reused each iteration)
    double *d_homographies = nullptr;  // All homographies: nbImages * 9
    
    // Image dimensions
    double *d_imageWidths = nullptr;
    double *d_imageHeights = nullptr;
    
    // Jacobian computation buffers (reused for all parameters)
    double *d_params = nullptr;
    double *d_perturbedParams = nullptr;
    double *d_baseHoms = nullptr;
    double *d_perturbedHoms = nullptr;
    double *d_blockResults = nullptr;
    
    // Full Jacobian / Hessian buffers
    double *d_JacobianT = nullptr; // N_params * M_points (Transposed for coalescing)
    double *d_Residuals = nullptr; // M_points
    double *d_JtJ = nullptr;       // N_params * N_params
    double *d_Jtr = nullptr;       // N_params

#ifdef CUDA_LM_SOLVE
    cusolverDnHandle_t solverHandle = nullptr;
    double* d_systemMatrix = nullptr; // NxN workspace
    double* d_delta = nullptr;        // N solution
    int* d_solverInfo = nullptr;
    void* d_solverWork = nullptr;
    size_t solverWorkSize = 0;
#endif

    int pointBlocks = 0;  // Cached for Jacobian computation
    
    // Batched Jacobian buffers
    static const int BATCH_SIZE = 32;
    double *d_perturbedParams_batch[BATCH_SIZE] = {nullptr};
    double *d_perturbedHoms_batch[BATCH_SIZE] = {nullptr};
    double *d_blockResults_batch[BATCH_SIZE] = {nullptr};
    
    // General data, no upload to GPU mem
    int nbPoints = 0;
    int nbImages = 0;

    void uploadCorrespondences(const std::vector<Eigen::MatrixXd>& correspondences);
    void uploadImageDimensions(const std::vector<double>& widths, const std::vector<double>& heights);
    void allocateJacobianBuffers(int nbImages, int nbPoints, int pointThreadsPerBlock);

    ~GpuOptimizationData();
};

class ParallelLM
{
protected :
    GpuOptimizationData gpuData;
    std::vector<Eigen::MatrixXd> correspondences;
    Eigen::VectorXd imageWidth;
    Eigen::VectorXd imageHeight;
    unsigned int referenceImage;
    unsigned int nbImages;

public:
    ParallelLM(const std::vector<Eigen::MatrixXd> &PointCorresp,
                    const Eigen::VectorXd imageWidths, const Eigen::VectorXd imageHeights,
                    const unsigned int referenceImageId = 0);
    ~ParallelLM() {}

    // This will be/start our orchestator
    int minimize(Eigen::VectorXd &a, const double &X, const unsigned int nbMaxIterations, const bool statVerbose = true);

#ifdef FULL_CPU_JACOBIAN
    Eigen::VectorXd computeResiduals(const std::vector<Eigen::Matrix3d> &homographies);
    void computeResidualJacobian(const Eigen::VectorXd &params, Eigen::MatrixXd &jacobi, const Eigen::VectorXd &currentResiduals);
#endif

protected:
    double computeError(GpuOptimizationData& data, std::vector<Eigen::Matrix3d> homographies, double* d_overrideHomographies = nullptr);

    void computeJacobi(const Eigen::VectorXd &params, Eigen::MatrixXd &jacobi, double Xcurrent);
#ifdef CUDA_LM_JACOBI
    void computeJtJAndGradientGPU(const Eigen::VectorXd &params, Eigen::MatrixXd &JtJ, Eigen::VectorXd &Jtr, bool paramsOnGPU = false);
#endif
    
    void computeHomographies(const Eigen::VectorXd &x, std::vector<Eigen::Matrix3d> &H) const;
#ifdef CUDA_LM_HOMOGRAPHIES
    void computeHomographiesGPUDevice(double* d_params, double* d_homographies);
#endif

#ifdef CUDA_LM_SOLVE
    void solveSystemGPU(int paramSize, double lambda);
#endif

    void computeKR(const Eigen::VectorXd &x, 
             std::vector<Eigen::Matrix3d> &Koriginal,
             std::vector<Eigen::Matrix3d> &Knew,
             std::vector<Eigen::Matrix3d> &R) const;
    Eigen::Matrix3d eulerAngle(const double &x, const double &y, const double &z) const;
    void readData(const Eigen::VectorXd &x,
                std::vector<double> &Rx,
                std::vector<double> &Ry,
                std::vector<double> &Rz,
                std::vector<double> &alpha) const;

    // Printing stats. Need to check if this is needed here or on device
    std::string statistics(const std::string &convergence, const double &initErr, const double &finalErr)const;


    unsigned int statisticNbIterations;
    unsigned int statisticNbJacobianComputations; // Will have to be seen if this is actually applicable
    unsigned int statisticsNbInnerIterations;
    bool verbose;
};

#endif