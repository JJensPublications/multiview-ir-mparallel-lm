#include "utils_cuda.h"

#include "utils.h"

void CUDA::Initialize()
{
    CUdevice device = 0;
    int driverVersion;
    int runtimeVersion;
    cudaDeviceProp deviceProp;
//  int deviceAttr[cudaDevAttrMax];

    GPU_ERRCHK( cudaSetDevice(device) );

    GPU_ERRCHK( cudaDriverGetVersion(&driverVersion) );

    GPU_ERRCHK( cudaRuntimeGetVersion(&runtimeVersion) );

    GPU_ERRCHK( cudaGetDeviceProperties(&deviceProp, device) );

//  for (int a = 1; a < cudaDevAttrMax; ++a)
//  {
//      GPU_ERRCHK( cudaDeviceGetAttribute(&deviceAttr[a], (cudaDeviceAttr)a, device) );            
//  }

    log_msg("  CUDA Driver Version / Runtime Version:        {}.{} / {}.{}",
           driverVersion / 1000, (driverVersion % 100) / 10,
           runtimeVersion / 1000, (runtimeVersion % 100) / 10);
    log_msg("  CUDA Capability Major.Minor Version Number:   {}.{}",
           deviceProp.major, deviceProp.minor);
    log_msg("  Device Name:                                  {}",
           deviceProp.name);
    log_msg("  Total Global Memory:                          {}",
           deviceProp.totalGlobalMem);
    log_msg("  Shared Memory Per Block:                      {}",
           deviceProp.sharedMemPerBlock);
    log_msg("  32-Bit Registers Per Block:                   {}",
           deviceProp.regsPerBlock);
    log_msg("  Warp Size:                                    {}",
            deviceProp.warpSize);
    log_msg("  Max Threads Per Block:                        {}",
           deviceProp.maxThreadsPerBlock);
    log_msg("  Max Threads Dimensions:                       [{}][{}][{}]",
           deviceProp.maxThreadsDim[0], deviceProp.maxThreadsDim[1], deviceProp.maxThreadsDim[2]);
    log_msg("  Max Grid Size:                                [{}][{}][{}]",
           deviceProp.maxGridSize[0], deviceProp.maxGridSize[1], deviceProp.maxGridSize[2]);
    log_msg("  Total Constant Memory:                        {}",
           deviceProp.totalConstMem);
    log_msg("  Multi Processor Count:                        {}",
           deviceProp.multiProcessorCount);
    log_msg("  Device Is integrated:                         {}",
           deviceProp.integrated);
    log_msg("  Device Can Map Host Memory:                   {}",
           deviceProp.canMapHostMemory);
    log_msg("  Device Concurrent Kernel Execution:           {}",
           deviceProp.concurrentKernels);

    // add more properties here if needed

    log_msg("");
}
