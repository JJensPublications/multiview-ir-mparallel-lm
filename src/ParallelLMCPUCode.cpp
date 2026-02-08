#include "ParallelLM.h"

ParallelLM::ParallelLM( const std::vector<Eigen::MatrixXd> &PointCorresp,
                        const Eigen::VectorXd imageWidths, const Eigen::VectorXd imageHeights,
                        const unsigned int referenceImageId)
                        :   correspondences(PointCorresp),
                            imageWidth(imageWidths),
                            imageHeight(imageHeights),
                            referenceImage(referenceImageId), 
                            nbImages(correspondences.size()){}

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
    computeHomographies(tempParams, leDifferentHomographies);
    
    Eigen::VectorXd resTmp = computeResiduals(leDifferentHomographies);
    jacobi.col(j) = (resTmp - currentResiduals) / delta;
  }
}
#endif

#pragma region Jacobi CPU
// Note: This isn't optimized
// Also: This will call the GPU error computation if CUDA_LM_ERROR is defined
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
        
        std::vector<Eigen::Matrix3d> leDifferentHomographies(nbImages);
        computeHomographies(tempParams, leDifferentHomographies);
        double Xtmp = computeError(gpuData, leDifferentHomographies);// f(P')

        Xtmp = (Xtmp - Xcurrent) / delta;  // for every line i : dX_i/da_j

        jacobi.col(j)[0] = Xtmp;
    }
}
#pragma endregion

#pragma region Homographies CPU
// CPU for now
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
  for(unsigned int i=0; i<nbImages; ++i){
    Rx[i]    = x[i];
    Ry[i]    = x[i + nbImages];
    Rz[i]    = x[i + 2 * nbImages];
    alpha[i] = x[i + 3 * nbImages];    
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