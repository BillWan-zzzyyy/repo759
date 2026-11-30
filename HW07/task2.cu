#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <random>

#include "reduce.cuh"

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

int main(int argc, char* argv[]) {
  if (argc != 3) {
    std::cerr << "Usage: " << argv[0] << " N threads_per_block\n";
    return 1;
  }

  const long n_arg = parse_positive(argv[1]);
  const long t_arg = parse_positive(argv[2]);
  if (n_arg == 0 || n_arg > (1L << 30) || t_arg == 0 || t_arg > 1024) {
    std::cerr << "N must be in [1, 2^30] and threads_per_block must be in "
                 "[1, 1024].\n";
    return 1;
  }
  const unsigned int N = static_cast<unsigned int>(n_arg);
  const unsigned int threads_per_block = static_cast<unsigned int>(t_arg);

  // random values in [-1, 1]
  float* h_input = new float[N];
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (unsigned int i = 0; i < N; ++i) {
    h_input[i] = dist(gen);
  }

  // output holds one partial sum per block of the first kernel call
  const unsigned int num_blocks =
      (N + 2 * threads_per_block - 1) / (2 * threads_per_block);
  float* d_input = nullptr;
  float* d_output = nullptr;
  cudaMalloc(&d_input, static_cast<size_t>(N) * sizeof(float));
  cudaMalloc(&d_output, static_cast<size_t>(num_blocks) * sizeof(float));
  cudaMemcpy(d_input, h_input, static_cast<size_t>(N) * sizeof(float),
             cudaMemcpyHostToDevice);

  cudaEvent_t start;
  cudaEvent_t stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  reduce(&d_input, &d_output, N, threads_per_block);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  // reduce leaves the sum in the first element of the input array
  float sum = 0.0f;
  cudaMemcpy(&sum, d_input, sizeof(float), cudaMemcpyDeviceToHost);

  std::cout << sum << "\n";
  std::cout << ms << "\n";

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_input);
  cudaFree(d_output);
  delete[] h_input;

  return 0;
}
