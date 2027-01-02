// GB10 capture for EMU-DEVICE-MATH-GAP-LIST-02.
// Read hexadecimal uint64_t input words on stdin; write input, I0 and I1 words.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

__global__ void bessel_kernel(const unsigned long long* input, unsigned long long* output, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double x;
  std::memcpy(&x, &input[i], sizeof x);
  double a = cyl_bessel_i0(x), b = cyl_bessel_i1(x);
  std::memcpy(&output[2 * i], &a, sizeof a);
  std::memcpy(&output[2 * i + 1], &b, sizeof b);
}

int main() {
  std::vector<unsigned long long> input;
  unsigned long long word;
  while (std::scanf("%llx", &word) == 1) input.push_back(word);
  if (input.empty()) return 2;
  const int n = int(input.size());
  unsigned long long *device_input = nullptr, *device_output = nullptr;
  if (cudaMalloc(&device_input, input.size() * sizeof *device_input) ||
      cudaMalloc(&device_output, input.size() * 2 * sizeof *device_output)) return 3;
  if (cudaMemcpy(device_input, input.data(), input.size() * sizeof *device_input, cudaMemcpyHostToDevice)) return 4;
  bessel_kernel<<<(n + 255) / 256, 256>>>(device_input, device_output, n);
  if (cudaDeviceSynchronize()) return 5;
  std::vector<unsigned long long> output(input.size() * 2);
  if (cudaMemcpy(output.data(), device_output, output.size() * sizeof *output.data(), cudaMemcpyDeviceToHost)) return 6;
  cudaFree(device_input);
  cudaFree(device_output);
  for (int i = 0; i < n; ++i)
    std::printf("%016llX %016llX %016llX\n", input[i], output[2 * i], output[2 * i + 1]);
  return 0;
}
