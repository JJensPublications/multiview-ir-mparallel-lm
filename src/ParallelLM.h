#ifndef ParallelLM_h
#define ParallelLM_h

#define CUDA_LM_ERROR

#pragma once
#include <Eigen/Dense>

struct GpuOptimizationData {
    double *d_pointsX = nullptr;
    double *d_pointsY = nullptr;

    double *d_partialErrors = nullptr;

    double* d_params = nullptr;        // Current parameter vector
    double* d_Hessian = nullptr;      // The P x P matrix (J^T * J)
    double* d_Gradient = nullptr;      // The P x 1 vector (J^T * epsilon)

    double* d_heights = nullptr;
    double* d_widths = nullptr;

    int nbPoints = 0;
    int nbImages = 0;
    int nbParams = 0;

    void uploadCorrespondences(const std::vector<Eigen::MatrixXd>& correspondences);
    void uploadMetadata(const Eigen::VectorXd& widths, const Eigen::VectorXd& heights);
    void initSolverMemory(int pCount);
    void updateParams(const Eigen::VectorXd& h_params);

    ~GpuOptimizationData();
};

class ParallelLM
{
protected :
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

protected:
    double computeError(GpuOptimizationData& data, std::vector<Eigen::Matrix3d> homographies);
    void computeNormalEquations(const Eigen::VectorXd &params, Eigen::MatrixXd &H, Eigen::VectorXd &g, GpuOptimizationData gpuData);
    void computeJacobi(const Eigen::VectorXd &params, Eigen::MatrixXd &jacobi);


    void computeHomographies(const Eigen::VectorXd &x, std::vector<Eigen::Matrix3d> &H) const;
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
    void errorStat(const Eigen::VectorXd &vecError, const Eigen::VectorXd &targetError) const; 

    // We do NOT need:
    // lMJacobian_A -> Needs to be computed on GPU -> Kernel(function)
    // lMCheckImprovement -> Needs to be computed on GPU -> Kernel
    
    void test();

    GpuOptimizationData gpuData;

    // Some stats. Dunno where we will put these yet so lets put them here first
    unsigned int statisticNbIterations;
    unsigned int statisticNbJacobianComputations; // Will have to be seen if this is actually applicable
    unsigned int statisticsNbInnerIterations;
    bool verbose;
};

#endif