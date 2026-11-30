#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <random>

#include "matmul.cuh"

// Returns the parsed value, or 0 if str is not a positive integer.
long parse_positive(const char* str) {
  char* end = nullptr;
  errno = 0;
  const long parsed = std::strtol(str, &end, 10);
  if (errno != 0 || end == str || *end != '\0' || parsed <= 0) {
    return 0;
  }
  return parsed;
}

// Copies the integer values into matrices of type T, runs one matmul version
// on the device, and prints the first and last element of C and the time.
template <typename T>
void run_matmul(void (*matmul)(const T*, const T*, T*, unsigned int,
                               unsigned int),
                const int* A_vals, const int* B_vals, unsigned int n,
                unsigned int block_dim) {
  const size_t size = static_cast<size_t>(n) * n;
  T* A = new T[size];
  T* B = new T[size];
  T* C = new T[size];
  for (size_t i = 0; i < size; ++i) {
    A[i] = static_cast<T>(A_vals[i]);
    B[i] = static_cast<T>(B_vals[i]);
  }

  T* d_A = nullptr;
  T* d_B = nullptr;
  T* d_C = nullptr;
  cudaMalloc(&d_A, size * sizeof(T));
  cudaMalloc(&d_B, size * sizeof(T));
  cudaMalloc(&d_C, size * sizeof(T));
  cudaMemcpy(d_A, A, size * sizeof(T), cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, B, size * sizeof(T), cudaMemcpyHostToDevice);

  cudaEvent_t start;
  cudaEvent_t stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  matmul(d_A, d_B, d_C, n, block_dim);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  cudaMemcpy(C, d_C, size * sizeof(T), cudaMemcpyDeviceToHost);

  // first element of C, last element of C, then the time in ms
  std::cout << C[0] << "\n";
  std::cout << C[size - 1] << "\n";
  std::cout << ms << "\n";

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);
  delete[] A;
  delete[] B;
  delete[] C;
}

int main(int argc, char* argv[]) {
  if (argc != 3) {
    std::cerr << "Usage: " << argv[0] << " n block_dim\n";
    return 1;
  }

  const long n_arg = parse_positive(argv[1]);
  const long b_arg = parse_positive(argv[2]);
  // block_dim x block_dim threads per block, at most 1024
  if (n_arg == 0 || b_arg == 0 || b_arg > 32) {
    std::cerr << "n must be a positive integer and block_dim must be in "
                 "[1, 32].\n";
    return 1;
  }
  const unsigned int n = static_cast<unsigned int>(n_arg);
  const unsigned int block_dim = static_cast<unsigned int>(b_arg);

  // random integers in [-10, 10], so the int, float and double versions all
  // multiply the same matrices and should print the same results
  const size_t size = static_cast<size_t>(n) * n;
  int* A_vals = new int[size];
  int* B_vals = new int[size];
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dist(-10, 10);
  for (size_t i = 0; i < size; ++i) {
    A_vals[i] = dist(gen);
    B_vals[i] = dist(gen);
  }

  run_matmul<int>(matmul_1, A_vals, B_vals, n, block_dim);
  run_matmul<float>(matmul_2, A_vals, B_vals, n, block_dim);
  run_matmul<double>(matmul_3, A_vals, B_vals, n, block_dim);

  delete[] A_vals;
  delete[] B_vals;

  return 0;
}
