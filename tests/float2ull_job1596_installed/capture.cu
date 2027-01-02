#include <cuda_runtime.h>

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Row {
  unsigned long long words[16];
};
constexpr unsigned count = 10;

__global__ void capture(const unsigned int* inputs, Row* outputs) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float a = __uint_as_float(inputs[i]);
  asm volatile("cvt.rmi.u64.f32 %0, %1;" : "=l"(outputs[i].words[0]) : "f"(a));
  asm volatile("cvt.rpi.u64.f32 %0, %1;" : "=l"(outputs[i].words[1]) : "f"(a));
  asm volatile("cvt.rni.u64.f32 %0, %1;" : "=l"(outputs[i].words[2]) : "f"(a));
  asm volatile("cvt.rzi.u64.f32 %0, %1;" : "=l"(outputs[i].words[3]) : "f"(a));
  asm volatile("cvt.rmi.ftz.u64.f32 %0, %1;" : "=l"(outputs[i].words[4]) : "f"(a));
  asm volatile("cvt.rpi.ftz.u64.f32 %0, %1;" : "=l"(outputs[i].words[5]) : "f"(a));
  asm volatile("cvt.rni.ftz.u64.f32 %0, %1;" : "=l"(outputs[i].words[6]) : "f"(a));
  asm volatile("cvt.rzi.ftz.u64.f32 %0, %1;" : "=l"(outputs[i].words[7]) : "f"(a));
  asm volatile("cvt.rmi.s64.f32 %0, %1;" : "=l"(outputs[i].words[8]) : "f"(a));
  asm volatile("cvt.rpi.s64.f32 %0, %1;" : "=l"(outputs[i].words[9]) : "f"(a));
  asm volatile("cvt.rni.s64.f32 %0, %1;" : "=l"(outputs[i].words[10]) : "f"(a));
  asm volatile("cvt.rzi.s64.f32 %0, %1;" : "=l"(outputs[i].words[11]) : "f"(a));
  asm volatile("cvt.rmi.ftz.s64.f32 %0, %1;" : "=l"(outputs[i].words[12]) : "f"(a));
  asm volatile("cvt.rpi.ftz.s64.f32 %0, %1;" : "=l"(outputs[i].words[13]) : "f"(a));
  asm volatile("cvt.rni.ftz.s64.f32 %0, %1;" : "=l"(outputs[i].words[14]) : "f"(a));
  asm volatile("cvt.rzi.ftz.s64.f32 %0, %1;" : "=l"(outputs[i].words[15]) : "f"(a));
}

bool ok(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
  return false;
}

int main(int argc, char** argv) {
  static_assert(sizeof(Row) == 128);
  if (argc != 3) return 2;
  std::ifstream input(argv[1]);
  std::vector<unsigned int> inputs(count);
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
  unsigned int* device_inputs = nullptr;
  Row* device_outputs = nullptr;
  constexpr auto input_bytes = count * sizeof(unsigned int);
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
