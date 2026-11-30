#include "matmul.cuh"

// Tiled matrix multiplication. Each block computes one block_dim x block_dim
// tile of C and walks over the matching tiles of A and B, loading one pair of
// tiles into shared memory at a time.
template <typename T>
__global__ void matmul_kernel(const T* A, const T* B, T* C, unsigned int n) {
  // dynamic shared memory: tile of A followed by tile of B
  extern __shared__ __align__(sizeof(double)) unsigned char shared[];
  T* s_A = reinterpret_cast<T*>(shared);
  T* s_B = s_A + blockDim.x * blockDim.y;

  const unsigned int tx = threadIdx.x;
  const unsigned int ty = threadIdx.y;
  const unsigned int bd = blockDim.x;
  const unsigned int row = blockIdx.y * bd + ty;
  const unsigned int col = blockIdx.x * bd + tx;

  T sum = 0;
  const unsigned int num_tiles = (n + bd - 1) / bd;
  for (unsigned int t = 0; t < num_tiles; ++t) {
    // entries outside the matrix are loaded as 0 so they add nothing
    const unsigned int a_col = t * bd + tx;
    const unsigned int b_row = t * bd + ty;
    s_A[ty * bd + tx] =
        (row < n && a_col < n) ? A[static_cast<size_t>(row) * n + a_col] : T(0);
    s_B[ty * bd + tx] =
        (b_row < n && col < n) ? B[static_cast<size_t>(b_row) * n + col] : T(0);
    __syncthreads();

    for (unsigned int k = 0; k < bd; ++k) {
      sum += s_A[ty * bd + k] * s_B[k * bd + tx];
    }
    // wait before the next tile overwrites shared memory
    __syncthreads();
  }

  if (row < n && col < n) {
    C[static_cast<size_t>(row) * n + col] = sum;
  }
}

template <typename T>
void matmul_tiled(const T* A, const T* B, T* C, unsigned int n,
                  unsigned int block_dim) {
  const unsigned int grid_dim = (n + block_dim - 1) / block_dim;
  const dim3 block(block_dim, block_dim);
  const dim3 grid(grid_dim, grid_dim);
  const size_t shared_bytes = 2 * block_dim * block_dim * sizeof(T);
  matmul_kernel<T><<<grid, block, shared_bytes>>>(A, B, C, n);
  cudaDeviceSynchronize();
}

__host__ void matmul_1(const int* A, const int* B, int* C, unsigned int n,
                       unsigned int block_dim) {
  matmul_tiled<int>(A, B, C, n, block_dim);
}

__host__ void matmul_2(const float* A, const float* B, float* C, unsigned int n,
                       unsigned int block_dim) {
  matmul_tiled<float>(A, B, C, n, block_dim);
}

__host__ void matmul_3(const double* A, const double* B, double* C,
                       unsigned int n, unsigned int block_dim) {
  matmul_tiled<double>(A, B, C, n, block_dim);
}
