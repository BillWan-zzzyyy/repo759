#include <utility>

#include "reduce.cuh"

__global__ void reduce_kernel(float* g_idata, float* g_odata, unsigned int n) {
  extern __shared__ float sdata[];

  const unsigned int tid = threadIdx.x;
  // each block covers 2 * blockDim.x elements of the input
  const unsigned int i = blockIdx.x * (blockDim.x * 2) + threadIdx.x;

  // first add during load: every thread adds two elements from global memory
  float sum = 0.0f;
  if (i < n) {
    sum = g_idata[i];
  }
  if (i + blockDim.x < n) {
    sum += g_idata[i + blockDim.x];
  }
  sdata[tid] = sum;
  __syncthreads();

  // sequential addressing, len is how many values are still left to add.
  // Rounding half up also works when blockDim.x is not a power of 2.
  for (unsigned int len = blockDim.x; len > 1;) {
    const unsigned int half = (len + 1) / 2;
    if (tid + half < len) {
      sdata[tid] += sdata[tid + half];
    }
    __syncthreads();
    len = half;
  }

  if (tid == 0) {
    g_odata[blockIdx.x] = sdata[0];
  }
}

__host__ void reduce(float** input, float** output, unsigned int N,
                     unsigned int threads_per_block) {
  const size_t shared_bytes = threads_per_block * sizeof(float);
  unsigned int n = N;
  // each call leaves one partial sum per block, repeat until one value is left
  while (n > 1) {
    const unsigned int num_blocks =
        (n + 2 * threads_per_block - 1) / (2 * threads_per_block);
    reduce_kernel<<<num_blocks, threads_per_block, shared_bytes>>>(
        *input, *output, n);
    // the partial sums are the input of the next call
    std::swap(*input, *output);
    n = num_blocks;
  }
  cudaDeviceSynchronize();
}
