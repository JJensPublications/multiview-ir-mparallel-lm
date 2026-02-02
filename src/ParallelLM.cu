#include "ParallelLM.h"

#include <string.h>

#include "../common/utils_cuda.h"

__global__
void print_hello()
{
    printf("hello from kernel!\n");
}

void ParallelLM::test()
{
    print_hello<<<1, 1>>>();
    GPU_ERRCHK( cudaPeekAtLastError() );

    GPU_ERRCHK( cudaDeviceSynchronize() );
}

