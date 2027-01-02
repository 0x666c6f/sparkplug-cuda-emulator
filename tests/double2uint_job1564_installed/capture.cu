#include <cuda_runtime.h>

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Row {
  unsigned int words[8];
};
constexpr unsigned count = 5;

__global__ void capture(const unsigned long long* inputs, Row* outputs) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  double a;
  asm("mov.b64 %0, %1;" : "=d"(a) : "l"(inputs[i]));
  outputs[i] = {{
      static_cast<unsigned int>(__double2uint_rd(a)),
      static_cast<unsigned int>(__double2uint_ru(a)),
      static_cast<unsigned int>(__double2uint_rn(a)),
      static_cast<unsigned int>(__double2uint_rz(a)),
      static_cast<unsigned int>(__double2int_rd(a)),
      static_cast<unsigned int>(__double2int_ru(a)),
      static_cast<unsigned int>(__double2int_rn(a)),
      static_cast<unsigned int>(__double2int_rz(a)),
  }};
}

bool ok(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
  return false;
}

int main(int argc, char** argv) {
  static_assert(sizeof(Row) == 32);
  if (argc != 3) return 2;
  std::ifstream input(argv[1]);
  std::vector<unsigned long long> inputs(count);
  std::vector<Row> outputs(count);
  for (auto& row : inputs) {
    if (!(input >> std::hex >> row)) return 2;
  }
  input >> std::ws;
  if (!input.eof()) return 2;
  cudaDeviceProp property{};
  if (!ok(cudaGetDeviceProperties(&property, 0), "device properties")) return 2;
  if (std::string(property.name).find("GB10") == std::string::npos || property.major != 12 || property.minor != 1) return 2;
  std::cerr << "Device " << property.name << ", sm_" << property.major << property.minor << '\n';
  unsigned long long* device_inputs = nullptr;
  Row* device_outputs = nullptr;
  constexpr auto input_bytes = count * sizeof(unsigned long long);
  constexpr auto bytes = count * sizeof(Row);
  if (!ok(cudaMalloc(&device_inputs, input_bytes), "allocate inputs") ||
      !ok(cudaMalloc(&device_outputs, bytes), "allocate outputs") ||
      !ok(cudaMemcpy(device_inputs, inputs.data(), input_bytes, cudaMemcpyHostToDevice), "upload")) {
    return 2;
  }
  capture<<<(count + 127) / 128, 128>>>(device_inputs, device_outputs);
  if (!ok(cudaGetLastError(), "launch") ||
      !ok(cudaMemcpy(outputs.data(), device_outputs, bytes, cudaMemcpyDeviceToHost), "capture") ||
      !ok(cudaFree(device_inputs), "free inputs") || !ok(cudaFree(device_outputs), "free outputs")) {
    return 2;
  }
  std::ofstream raw(argv[2], std::ios::binary);
  raw.write(reinterpret_cast<const char*>(outputs.data()), bytes);
  raw.close();
  return raw ? 0 : 2;
}
