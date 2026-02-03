#ifndef ParallelLM_h
#define ParallelLM_h

#pragma once
#include <Eigen/Dense>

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
    double error(std::vector<Eigen::Matrix3d> homographies, std::vector<Eigen::MatrixXd> correspondences, int nbImages);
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
    std::string statistics(const std::string &convergence, const Eigen::VectorXd &initErr, const Eigen::VectorXd &finalErr)const;
    void errorStat(const Eigen::VectorXd &vecError, const Eigen::VectorXd &targetError) const; 

    // We do NOT need:
    // lMJacobian_A -> Needs to be computed on GPU -> Kernel(function)
    // lMCheckImprovement -> Needs to be computed on GPU -> Kernel
    
    void test();


    // Some stats. Dunno where we will put these yet so lets put them here first
    unsigned int statisticNbIterations;
    unsigned int statisticNbJacobianComputations; // Will have to be seen if this is actually applicable
    unsigned int statisticsNbInnerIterations;
    bool verbose;
};

struct ParallelLMDeviceData {
    int nbImages;
};

#endif