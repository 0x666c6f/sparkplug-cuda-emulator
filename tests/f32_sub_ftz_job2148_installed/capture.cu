#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct Input { unsigned left, right; };
struct Result { unsigned plain, ftz, no_operand_flush, no_result_flush, no_zero_sign; };

__device__ float subtract(float left, float right) {
  float result;
  asm volatile("sub.rn.f32 %0,%1,%2;" : "=f"(result) : "f"(left), "f"(right));
  return result;
}

__device__ float subtract_ftz(float left, float right) {
  float result;
  asm volatile("sub.rn.ftz.f32 %0,%1,%2;" : "=f"(result) : "f"(left), "f"(right));
  return result;
}

__device__ unsigned flush(unsigned word) {
  return (word & 0x7f800000u) ? word : (word & 0x80000000u);
}

__global__ void capture(const Input* inputs, Result* outputs) {
  const auto [left, right] = inputs[threadIdx.x];
  const float a = __uint_as_float(left), b = __uint_as_float(right);
  const unsigned plain = __float_as_uint(subtract(a, b));
  const unsigned ftz = __float_as_uint(subtract_ftz(a, b));
  outputs[threadIdx.x] = {plain, ftz, flush(plain),
    __float_as_uint(subtract(__uint_as_float(flush(left)), __uint_as_float(flush(right)))),
    ftz == 0x80000000u ? 0u : ftz};
}

void check(cudaError_t result) {
  if (result != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(1);
  }
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  FILE* file = std::fopen(argv[1], "r");
  if (!file) return 2;
  Input inputs[8];
  Result outputs[8];
  for (auto& row : inputs)
    if (std::fscanf(file, "%x %x", &row.left, &row.right) != 2) return 2;
  unsigned extra;
  if (std::fscanf(file, "%x", &extra) != EOF || !std::feof(file) || std::fclose(file)) return 2;

  int device, runtime;
  cudaDeviceProp property{};
  check(cudaGetDevice(&device));
  check(cudaGetDeviceProperties(&property, device));
  check(cudaRuntimeGetVersion(&runtime));
  std::fprintf(stderr, "%s sm_%d%d runtime %d\n", property.name, property.major, property.minor, runtime);
  if (!std::strstr(property.name, "GB10") || property.major != 12 || property.minor != 1) return 3;
  Input* input_device;
  Result* output_device;
  check(cudaMalloc(&input_device, sizeof(inputs)));
  check(cudaMalloc(&output_device, sizeof(outputs)));
  check(cudaMemcpy(input_device, inputs, sizeof(inputs), cudaMemcpyHostToDevice));
  capture<<<1, 8>>>(input_device, output_device);
  check(cudaGetLastError());
  check(cudaMemcpy(outputs, output_device, sizeof(outputs), cudaMemcpyDeviceToHost));
  check(cudaFree(output_device));
  check(cudaFree(input_device));
  for (int i = 0; i < 8; ++i) {
    const auto& row = outputs[i];
    std::printf("%08x %08x %08x %08x %08x %08x %08x\n", inputs[i].left, inputs[i].right,
      row.plain, row.ftz, row.no_operand_flush, row.no_result_flush, row.no_zero_sign);
  }
}
