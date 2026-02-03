#include "ParallelLM.h"

#include <string.h>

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

#pragma region Kernels
/*__device__
void error_kernel(const double* x, const double* correspondences, int nbImages, int numCorr, double lamda, double *error_per_corr)
{
    // TODO1 implement
}

__device__
void jacobian_kernel(double* uData, double* J, const int uSize, const int goalSize)
{
    // TODO3 implement
}*/

#pragma endregion

#pragma region Host

int ParallelLM::minimize(Eigen::VectorXd &params, const double &goal, const unsigned int nbMaxIteration, const bool statVerbose)
{
    verbose = statVerbose;
    statisticNbIterations = statisticNbJacobianComputations = statisticsNbInnerIterations = 0;

    // TODO potentially: homographies on GPU. For now: CPU.
    // Init Error
    std::vector<Eigen::Matrix3d> homographies(nbImages);
    computeHomographies(params,homographies);
    double rawError = error(homographies, correspondences, nbImages);
    double initialError = rawError - goal;

    // TODO3 this.
    Eigen::MatrixXd jacobi(1,params.size());
    computeJacobi(params, jacobi);

    // TODO2 This seems... odd - we need to do N later again. Maybe parallel?
    Eigen::MatrixXd N(jacobi.transpose()*jacobi);
    double average = 0.0;
    for(unsigned int i=0; i<N.rows(); ++i)
        average += N(i,i);
    double lambda = 1.0e-3 * average/(double)N.rows();

    for(unsigned int iter=0; iter<nbMaxIteration; ++iter)
    {
        if (iter % 1000 == 0)
        {
            std::cout << "Iter: " << iter << "/" << nbMaxIteration << std::endl;
        }

        // Error (and jacobi if needed)
        double epsilon;
        if (iter > 0) {
            computeJacobi(params, jacobi);
            computeHomographies(params,homographies);
            epsilon = goal - error(homographies, correspondences, nbImages);
        }
        else
        {
            epsilon = goal - rawError;
        }

        // iteration to update lambda if not adapted
        unsigned int counter = 0;
        bool accepted = false; // true if an iteration makes improvement
        do{
            // find delta
            // TODO parallel solver (also: this is inefficient as hell as we compute jtranspose*j twice here, and another time earlier. what.)
            Eigen::VectorXd delta(params.size());
            Eigen::MatrixXd Id(jacobi.transpose()*jacobi);
            Id.setIdentity();
            delta = (jacobi.transpose()*jacobi + lambda*Id).jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(jacobi.transpose()*epsilon);

            // update parameters
            Eigen::VectorXd newParams(params + delta);

            // compute new error vector
            std::vector<Eigen::Matrix3d> newHomographies(nbImages);
            computeHomographies(newParams,newHomographies);
            double epsilon2 = goal-error(newHomographies, correspondences, nbImages);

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

            // counter
            ++counter;
            if(counter > 100){
                // TODO stats.
                log_msg("No more!");
                log_msg("IterNum: {}", statisticNbIterations);
                log_msg("InnerIter: {}", statisticsNbInnerIterations);
                log_msg("JacobNum: {}", statisticNbJacobianComputations);
                //if(verbose) std::cout << statistics("true",initialError,(error(a)-X));
                return 1;
            }
            ++statisticsNbInnerIterations;

        }while(accepted == false); // end of an iteration

        ++statisticNbIterations;
    }

    // TODO other stats?
    log_msg("IterNum: {}", statisticNbIterations);
    log_msg("InnerIter: {}", statisticsNbInnerIterations);
    log_msg("JacobNum: {}", statisticNbJacobianComputations);

    return 1;
}

double ParallelLM::error(std::vector<Eigen::Matrix3d> homographies, std::vector<Eigen::MatrixXd> correspondences, int nbImages)
{
    // TODO1 implement parallel
    double error = 0;
    Eigen::Vector3d pt;
    double lambda = 0.01;
    for(unsigned int i=0; i<correspondences[0].rows(); ++i){
        // modified to do x and y transform
        // compute the average value of transformed y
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

        // error = sum of the y-difference with the y-average
        for(unsigned int j=0; j<nbImages; j++){
        Eigen::Vector3d tmp = correspondences[j].row(i).transpose();
        Eigen::Vector3d pt = homographies[j] * tmp;
        pt /= pt(2);
        double dx = x_avg - pt(0);
        double dy = y_avg - pt(1);
        error += lambda * dx * dx + dy * dy;
        }
    }
    return error;
}

// Note: This isn't optimized whatsoever.
void ParallelLM::computeJacobi(const Eigen::VectorXd &params, Eigen::MatrixXd &jacobi)
{
    // statistic
    ++statisticNbJacobianComputations;

    // Jacobian computation
    Eigen::VectorXd aTmp(params);
    std::vector<Eigen::Matrix3d> homographies(nbImages);
    computeHomographies(params,homographies);
    double Xcurrent = error(homographies, correspondences, nbImages);

    // can be computed column per column
    for(unsigned int j=0; j<params.size(); ++j)
    {
        double delta = std::max(std::min(std::fabs(params[j])*1.0e-4,1.0e-6),1.0e-13); // cf multiple view geometry, 2nd ed., page 602

        aTmp = params;
        aTmp[j] += delta;                    // P'[j] = P[j] + delta

        
        computeHomographies(aTmp, homographies);
        double Xtmp = error(homographies, correspondences, nbImages);  // f(P')
        Xtmp = (Xtmp - Xcurrent) / delta;  // for every line i : dX_i/da_j

        jacobi.col(j).setConstant(Xtmp);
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