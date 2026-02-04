#ifndef ParallelLM_h
#define ParallelLM_h

#define CUDA_LM_ERROR

#pragma once
#include <Eigen/Dense>

struct GpuOptimizationData {
    const std::vector<Eigen::MatrixXd> stored_correspondences;
    double *d_pointsX = nullptr;
    double *d_pointsY = nullptr;
    double *d_partialErrors = nullptr;
    double *d_homographies = nullptr;  // All homographies: nbImages * 9
    double *d_imageWidths = nullptr;
    double *d_imageHeights = nullptr;
    int nbPoints = 0;
    int nbImages = 0;

    void uploadCorrespondences(const std::vector<Eigen::MatrixXd>& correspondences);
    void uploadImageDimensions(const std::vector<double>& widths, const std::vector<double>& heights);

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
    void computeJacobi(const Eigen::VectorXd &params, Eigen::MatrixXd &jacobi);
    void computeJacobiGPU(const Eigen::VectorXd &params, Eigen::MatrixXd &jacobi);
    void computeHomographiesGPU(const Eigen::VectorXd &x, std::vector<Eigen::Matrix3d> &H);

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