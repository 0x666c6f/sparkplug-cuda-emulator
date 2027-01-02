#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

struct Input {
  unsigned long long a, b, c;
  unsigned mode;
};
struct Output {
  unsigned long long fused, changed_mode, split;
};

__global__ void capture(const Input* inputs, Output* outputs, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const Input row = inputs[i];
  constexpr cudaRoundMode modes[]{cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};
  const auto mode = modes[row.mode];
  const double a = __longlong_as_double(row.a);
  const double b = __longlong_as_double(row.b);
  const double c = __longlong_as_double(row.c);
  outputs[i] = {
      static_cast<unsigned long long>(__double_as_longlong(fma(a, b, c, mode))),
      static_cast<unsigned long long>(__double_as_longlong(fma(a, b, c, modes[(row.mode + 1) % 4]))),
      static_cast<unsigned long long>(__double_as_longlong(dadd(dmul(a, b, mode), c, mode))),
  };
}

bool ok(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
  return false;
}

int main(int argc, char** argv) {
  static_assert(sizeof(Output) == 24);
  if (argc != 3) return 2;
  std::ifstream input(argv[1]);
  if (!input) return 2;
  std::vector<Input> inputs;
  Input row{};
  while (input >> std::dec >> row.mode >> std::hex >> row.a >> row.b >> row.c) {
    if (row.mode >= 4) return 2;
    inputs.push_back(row);
  }
  if (!input.eof() || inputs.size() != 1472) return 2;

  cudaDeviceProp property{};
  if (!ok(cudaGetDeviceProperties(&property, 0), "device properties")) return 2;
  if (property.major != 12 || property.minor != 1) return 2;
  std::cerr << "Device " << property.name << ", sm_" << property.major << property.minor << '\n';
  std::vector<Output> outputs(inputs.size());
  Input* device_inputs = nullptr;
  Output* device_outputs = nullptr;
  const auto input_size = inputs.size() * sizeof(Input);
  const auto output_size = outputs.size() * sizeof(Output);
  if (!ok(cudaMalloc(&device_inputs, input_size), "allocate inputs") ||
      !ok(cudaMalloc(&device_outputs, output_size), "allocate outputs") ||
      !ok(cudaMemcpy(device_inputs, inputs.data(), input_size, cudaMemcpyHostToDevice), "upload")) {
    return 2;
  }
  capture<<<(inputs.size() + 127) / 128, 128>>>(device_inputs, device_outputs, inputs.size());
  if (!ok(cudaGetLastError(), "launch") ||
      !ok(cudaMemcpy(outputs.data(), device_outputs, output_size, cudaMemcpyDeviceToHost), "capture") ||
      !ok(cudaFree(device_inputs), "free inputs") || !ok(cudaFree(device_outputs), "free outputs")) {
    return 2;
  }
  std::ofstream raw(argv[2], std::ios::binary);
  raw.write(reinterpret_cast<const char*>(outputs.data()), output_size);
  raw.close();
  return raw ? 0 : 2;
}
