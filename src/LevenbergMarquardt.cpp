#include "LevenbergMarquardt.hpp"

#include <cmath>
#include <iostream>
#include <fstream> 

#include "utils.h"

///////////////////////////////////////////////////////////////////////
/// This function solves a non-linear system. 
/// the a vector is the unknown
/// the b vector is the const data
/// The vector X corresponds to the state we want to reach : we want X=f(a,b).
/// This function returns 1 if an acceptable solution has been found before the nbMaxIteration iterations.
/// This algorithm is detailed in the "Multiple View Geometry", Hartley & Zisserman, 2nd edition, page 605.
int LevenbergMarquardt::minimize(Eigen::VectorXd &a, const Eigen::VectorXd &X, const unsigned int nbMaxIteration, const bool statVerbose)
{
  // verbose
  verbose = statVerbose;

  // statistic reset
  statisticNbIterations = statisticsNbInnerIterations = statisticNbJacobianComputations = 0;
  Eigen::VectorXd oldError = error(a);
  Eigen::VectorXd initialError(oldError-X);
  double newError = 0.0;

  // Jacobian matrix for 'a'
  Eigen::MatrixXd J;

#ifdef FULL_CPU_JACOBIAN
  // If FULL_CPU_JACOBIAN is defined we need to properly size the Jacobian and compute it using residuals
  // But first let's handle the initialization
  Eigen::VectorXd currentResiduals = computeResiduals(a);
  J.resize(currentResiduals.size(), a.size());
  
  // Custom Jacobian computation for residuals
  computeResidualJacobian(a, J, currentResiduals);
#else
  J.resize(X.size(),a.size());
  // compute the jacobian
  levenbergMarquardtJacobian_A(a,J, oldError);
#endif

  // lambda parameter : decides if LM is a Gauss-Newton method or a gradient descent method.
  // lambda = 1.0e-3 x average of diag(N=J^T.J)  is a typical starting value.
  Eigen::MatrixXd N(J.transpose()*J);
  double average = 0.0;
  for(unsigned int i=0; i<N.rows(); ++i)
    average += N(i,i);
  double lambda = 1.0e-3 * average/(double)N.rows();

  log_msg("InitError: {:.6g}", initialError.norm());
  // start the iterative process
  for(unsigned int iter=0; iter<nbMaxIteration; ++iter)
  {
    if (iter % 1000 == 0)
    {
      log_msg("Iter: {}/{}", iter, nbMaxIteration);
      if (iter != 0) log_msg("NewError: {:.6g}", newError);
    }
    
    // compute the jacobian
    Eigen::VectorXd epsilon;
    Eigen::VectorXd solverRHS;

    #ifdef FULL_CPU_JACOBIAN
      // Recompute base residuals for accurate jacobian as 'a' has changed
      currentResiduals = computeResiduals(a); 
      computeResidualJacobian(a, J, currentResiduals);
      
      // For the RHS of normal equations: J^T * (Target - Current)
      // Target residuals are 0.
      solverRHS = -currentResiduals;
      
      // For checking improvement, we use the scalar error
      epsilon = X - oldError;
    #else
      levenbergMarquardtJacobian_A(a,J, oldError);
      // error vector
      epsilon = X-oldError;
      solverRHS = epsilon;
    #endif

    // iteration to update lambda if not adapted
    unsigned int counter = 0;
    bool accepted = false; // true if an iteration makes improvement

    do{
      // find delta
      Eigen::MatrixXd Id(J.transpose()*J);
      Id.setIdentity();
      Eigen::VectorXd delta_a = (J.transpose()*J + lambda*Id).llt().solve(J.transpose()*solverRHS);
      // update parameters
      Eigen::VectorXd a2(a + delta_a);

      // compute new error vector
      Eigen::VectorXd newErrorVec = error(a2);
      
      // compare error
      Eigen::VectorXd epsilon2(X-newErrorVec);

      if(levenbergMarquardtCheckImprovement(epsilon, epsilon2) == true) // if better
      {
        lambda /= 10.0;
        a = a2;
        accepted = true;
        oldError = newErrorVec;
        newError = epsilon2.norm();
      }else
      {
        lambda *= 10.0;
        accepted = false;
      }

      // counter
      ++counter;
      if(counter > 100){
        log_msg("{}", statistics("true",initialError,(error(a)-X)));
        return 1;
      }
      ++statisticsNbInnerIterations;

    }while(accepted == false); // end of an iteration

    // statistic
    ++statisticNbIterations;

    } // end of all iteration

  // statistic
  log_msg("{}", statistics("false",initialError,(error(a)-X)));

  return 0;
}


///////////////////////////////////////////////////////////////////////
/// This function computes the jacobian of 'a'.
/// This function is not optimized (a lot of 0 are computed for nothing) but can be adapted to every partitioned data.
/// This algorithm is detailed in the "Multiple View Geometry", Hartley & Zisserman, 2nd edition, page 602-605.
void LevenbergMarquardt::levenbergMarquardtJacobian_A(const Eigen::VectorXd &a, Eigen::MatrixXd &jacobian_A, const Eigen::VectorXd &Xcurrent)
{
  // statistic
  ++statisticNbJacobianComputations;

  // Jacobian computation
  Eigen::VectorXd aTmp(a);

  // can be computed column per column
  for(unsigned int j=0; j<a.size(); ++j)
  {
    double delta = std::max(std::min(std::fabs(a[j])*1.0e-4,1.0e-6),1.0e-13); // cf multiple view geometry, 2nd ed., page 602

    aTmp = a;
    aTmp[j] += delta;                  // P'[j] = P[j] + delta

    Eigen::VectorXd Xtmp = error(aTmp);  // f(P')
    Xtmp = (Xtmp - Xcurrent) / delta;  // for every line i : dX_i/da_j

    jacobian_A.col(j) = Xtmp;
  }
}

#ifdef FULL_CPU_JACOBIAN
void LevenbergMarquardt::computeResidualJacobian(const Eigen::VectorXd &a, Eigen::MatrixXd &jacobian, const Eigen::VectorXd &currentResiduals)
{
  // statistic
  ++statisticNbJacobianComputations;

  Eigen::VectorXd aTmp(a);
  for(unsigned int j=0; j<a.size(); ++j)
  {
    double delta = std::max(std::min(std::fabs(a[j])*1.0e-4,1.0e-6),1.0e-13); // cf multiple view geometry, 2nd ed., page 602
    aTmp = a;
    aTmp[j] += delta;
    Eigen::VectorXd resTmp = computeResiduals(aTmp);
    jacobian.col(j) = (resTmp - currentResiduals) / delta;
  }
}
#endif


///////////////////////////////////////////////////////////////////////
/// return true if the error has decreased, false if the error has increased
bool LevenbergMarquardt::levenbergMarquardtCheckImprovement(const Eigen::VectorXd &epsilonBefore, const Eigen::VectorXd &epsilonAfter) const
{
  double sumBefore = 0.0;
  double sumAfter  = 0.0;

  for(unsigned int i=0; i<epsilonBefore.size(); ++i)
   {
     sumBefore += epsilonBefore[i] * epsilonBefore[i]; //fabs(epsilonBefore[i]);
     sumAfter  += epsilonAfter[i]  * epsilonAfter[i];  //fabs(epsilonAfter[i]);
   }

  return sumBefore > sumAfter;
}


///////////////////////////////////////////////////////////////////////
/// return true if the error has decreased, false if the error has increased

///////////////////////////////////////////////////////////////////////
/// print the minimization statistics
std::string LevenbergMarquardt::statistics(const std::string &convergence, const Eigen::VectorXd &initErr, const Eigen::VectorXd &finalErr)const
{
  std::ostringstream stat;
  stat << "    convergence reached  : " << convergence << std::endl
       << "    iterations           : " << statisticNbIterations << std::endl
       << "    inner iterations     : " << statisticsNbInnerIterations << std::endl
       << "    jacobian computation : " << statisticNbJacobianComputations << std::endl
       << "    initial error        : " << initErr.transpose() << std::endl
       << "    final error          : " << finalErr.transpose() << std::endl;
 
  return stat.str();
}



