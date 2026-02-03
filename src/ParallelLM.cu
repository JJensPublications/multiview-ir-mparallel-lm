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
__global__
void errorSum_kernel(std::vector<double>* x_data, std::vector<double>* y_data, double* xSums, double* ySums, int nbImgs, int sharedMemStep)
{
    // TODO1 implement
    extern __shared__ double shared_mem[];
    double* input_x = (double*)shared_mem;
    double* input_y = (double*)&shared_mem[sharedMemStep];

    unsigned int startImgSegment = 2 * blockDim.x * blockIdx.x;
    unsigned int startImg = startImgSegment + threadIdx.x;
    unsigned int correspondence = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int cursor = threadIdx.x;

    // BoundsCheck
    if(startImg + blockDim.x > nbImgs) // >= special case -> ungerade
    {
        input_x[cursor] = x_data->at(startImg) + x_data->at(startImg + blockDim.x);
        input_y[cursor] = y_data->at(startImg) + y_data->at(startImg + blockDim.x);
        __syncthreads();

        for (unsigned int stride = blockDim.x/2; stride >= 1; stride /= 2) {
            if (cursor < stride) {
                input_x[cursor] += input_x[cursor + stride];
                input_y[cursor] += input_y[cursor + stride];
            }
            __syncthreads();
        }
        if(cursor == 0) {
            xSums[correspondence] += input_x[0];
            ySums[correspondence] += input_y[0];
            __threadfence(); // TODO needed?
        }
    }
}

__global__
void jacobian_kernel(double* uData, double* J, const int uSize, const int goalSize)
{
    // TODO3 implement
}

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

    double newError;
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
            rawError = error(homographies, correspondences, nbImages);
        }
        epsilon = goal - rawError;

        // iteration to update lambda if not adapted
        unsigned int counter = 0;
        bool accepted = false; // true if an iteration makes improvement
        do{
            // find delta
            // TODO4 parallel solver (also: this is inefficient as hell as we compute jtranspose*j twice here, and another time earlier. what.)
            Eigen::VectorXd delta(params.size());
            Eigen::MatrixXd Id(jacobi.transpose()*jacobi);
            Id.setIdentity();
            delta = (jacobi.transpose()*jacobi + lambda*Id).jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(jacobi.transpose()*epsilon);

            // update parameters
            Eigen::VectorXd newParams(params + delta);

            // compute new error vector
            std::vector<Eigen::Matrix3d> newHomographies(nbImages);
            computeHomographies(newParams,newHomographies);
            newError = error(newHomographies, correspondences, nbImages);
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

double ParallelLM::error(std::vector<Eigen::Matrix3d> homographies, std::vector<Eigen::MatrixXd> correspondences, int nbImages)
{
    // Prepare data (some of this might change)
    std::vector<double> h_homographies;
    for(const auto& H : homographies) {
        for(int i=0; i<9; ++i) h_homographies.push_back(H.data()[i]); 
    }
    int nbPoints = correspondences[0].rows();
    std::vector<double> x_points, y_points;
    std::vector<double> *x_points_in, *y_points_in;
    // TODO better?
    for(int i=0; i<nbPoints; ++i) {
        for(const auto& img : correspondences) {
            x_points.push_back(img(i, 0)); // x
            y_points.push_back(img(i, 1)); // y
        }
    }
    int dataSize = x_points.size() * sizeof(double);

    std::vector<double> xSums, ySums;
    double* devXSums,* devYSums;
    // Memory
    GPU_ERRCHK(cudaMalloc(&devXSums, nbPoints * sizeof(double)));
    GPU_ERRCHK(cudaMalloc(&devYSums, nbPoints * sizeof(double)));
    GPU_ERRCHK(cudaMalloc(&x_points_in, dataSize));
    GPU_ERRCHK(cudaMalloc(&y_points_in, dataSize));
    GPU_ERRCHK(cudaMemcpy(x_points_in, x_points.data(),
           dataSize,
           cudaMemcpyHostToDevice));
    GPU_ERRCHK(cudaMemcpy(y_points_in, y_points.data(),
           dataSize,
           cudaMemcpyHostToDevice));

    
    int blockX = nbImages/2;
    int blockY = nbPoints;
    int gridX = 1;
    int gridY = 1;
    if (nbImages/2 > 32) {
        blockX = 32;
        gridX = ceil((nbImages/2)/32);
    }
    if (nbPoints > 32) {
        blockY = 32;
        gridY = ceil(nbPoints/32);
    }
    dim3 dimGrid(gridX, gridY);
    dim3 dimBlock(blockX, blockY, 1);
    unsigned int sharedMemSize = blockX * sizeof(double) * 2;

    errorSum_kernel<<<dimGrid, dimBlock, sharedMemSize>>>(x_points_in, y_points_in, devXSums, devYSums, nbImages, sharedMemSize/2);

    GPU_ERRCHK(cudaMemcpy(&xSums, devXSums, sizeof(double), cudaMemcpyDeviceToHost));
    GPU_ERRCHK(cudaMemcpy(&ySums, devYSums, sizeof(double), cudaMemcpyDeviceToHost));
    GPU_ERRCHK( cudaPeekAtLastError() );
    GPU_ERRCHK( cudaDeviceSynchronize() );
    cudaFree(devXSums);
    cudaFree(devYSums);

    double error;
    errorDiffSumAvg_kernel<<<>>>
    GPU_ERRCHK( cudaPeekAtLastError() );
    GPU_ERRCHK( cudaDeviceSynchronize() );
    cudaFree(x_points_in);
    cudaFree(y_points_in);

    return error;

    double error = 0;
    Eigen::Vector3d pt;
    double lambda = 0.01;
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