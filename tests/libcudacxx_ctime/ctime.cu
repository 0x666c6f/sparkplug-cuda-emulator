// SPDX-License-Identifier: Apache-2.0
// <cuda/std/ctime> in a kernel: clock, time, timespec_get and difftime. The same source for nvcc and for the emulator.
// ctime IN OUT: IN has 2,048 rows of 4 words (an end, a start, and a timespec); OUT gets 4 words of 8 bytes for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/bit>
#include <cuda/std/ctime>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <vector>
namespace cs = cuda::std;
static_assert(cs::is_same_v<decltype(cs::clock()), cs::clock_t> && cs::is_same_v<decltype(cs::time(nullptr)), cs::time_t> && cs::is_same_v<decltype(cs::difftime(1, 0)), double>);
static_assert(noexcept(cs::clock()) && noexcept(cs::time(nullptr)) && cs::difftime(7, 9) == -2.0 && TIME_UTC != 0);
static_assert(cs::is_same_v<decltype(cs::timespec{}.tv_sec), cs::time_t> && cs::is_same_v<decltype(cs::timespec{}.tv_nsec), long>);
struct Kernel { __device__ void operator()(const int64_t* in, uint64_t* out, cs::time_t lo) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const int64_t* x = in + 4 * r; uint64_t* o = out + 4 * r;
  const cs::clock_t c0 = cs::clock(); uint64_t s = uint64_t(x[0]); for (uint32_t i = 0; i < 64 + r % 64; ++i) s = s * 6364136223846793005ull + 1442695040888963407ull;
  const cs::clock_t c1 = cs::clock() + cs::clock_t(s & 0);
  cs::time_t v = -1; const cs::time_t t = cs::time(&v);
  cs::timespec ts{}; const int got = cs::timespec_get(&ts, TIME_UTC);
  cs::timespec kept{x[2], long(x[3])}; const int other = cs::timespec_get(&kept, TIME_UTC + 1); const int none = cs::timespec_get(nullptr, TIME_UTC);
  uint64_t f = 0;
  f |= uint64_t(c1 >= c0) << 0; f |= uint64_t(v == t) << 1;
  // a GB10 counts the seconds of its global timer: the host's monotonic clock and some seconds more (14 on the Spark of the capture), not of the calendar
  f |= uint64_t(t >= lo - 2 && t <= lo + 600) << 2;
  f |= uint64_t(got == TIME_UTC) << 3; f |= uint64_t(ts.tv_nsec >= 0 && ts.tv_nsec < 1000000000) << 4; f |= uint64_t(ts.tv_sec >= t && ts.tv_sec <= t + 1) << 5;
  f |= uint64_t(other == 0) << 6; f |= uint64_t(none == 0) << 7;
  o[0] = f;
#ifdef FAULT_SWAP  // start and end the other way round
  const double d = cs::difftime(x[1], x[0]);
#else
  const double d = cs::difftime(x[0], x[1]);
#endif
  o[1] = cs::bit_cast<uint64_t>(d); o[2] = uint64_t(kept.tv_sec); o[3] = uint64_t(kept.tv_nsec);
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; int64_t* in; uint64_t* out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint64_t> h(kRows * 4);
  if (!from || !to || std::fread(h.data(), 8, kRows * 4, from) != kRows * 4 || cudaMalloc(&in, kRows * 32) || cudaMalloc(&out, kRows * 32) || cudaMemcpy(in, h.data(), kRows * 32, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 32)) return 1;
  timespec now{}; clock_gettime(CLOCK_MONOTONIC, &now); const cs::time_t lo = now.tv_sec;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const int64_t*)in, out, lo); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 32, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 8, kRows * 4, to) != kRows * 4) return 1;
  return std::fclose(to);
}
