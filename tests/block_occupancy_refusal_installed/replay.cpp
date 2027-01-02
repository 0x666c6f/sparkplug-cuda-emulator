// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#ifndef CHECK_CUDA_13_5
#include <block_occupancy.h>
#include <runtime_state.h>
#endif

#include <cstdio>
#include <cstring>
#include <initializer_list>

using Basic = cudaError_t (CUDARTAPI *)(int*, const void*, int, size_t);
using WithFlags = cudaError_t (CUDARTAPI *)(int*, const void*, int, size_t, unsigned);
Basic basic = &cudaOccupancyMaxActiveBlocksPerMultiprocessor;
WithFlags with_flags = &cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags;

#ifndef CHECK_CUDA_13_5
namespace {

void empty_kernel() {}

constexpr size_t default_limit = 49152;

bool query(bool flagged, int threads, unsigned flags, int initial, bool clobber,
           size_t bytes = 0, bool wrong_limit = false) {
  struct {
    unsigned before;
    int count;
    unsigned after;
  } output{0xface, initial, 0xfeed};

  const auto* kernel = reinterpret_cast<const void*>(&empty_kernel);
  const size_t requested = wrong_limit && bytes == default_limit + 1 ? default_limit : bytes;
  const auto status = flagged ? with_flags(&output.count, kernel, threads, requested, flags)
                              : basic(&output.count, kernel, threads, requested);
  const auto peek = emu::rt::peek_last_error();
  const auto taken = emu::rt::take_last_error();
  const auto cleared = emu::rt::peek_last_error();
  if (clobber && status != cudaSuccess) output.count = 0;
  std::printf("%s %zu %d %zu %u %d %d %d %d %d\n", flagged ? "F" : "B", default_limit,
              threads, bytes, flags, int(status), output.count, int(peek), int(taken), int(cleared));
  return output.before == 0xface && output.after == 0xfeed;
}

}  // namespace

int main(int argc, char** argv) {
  const bool alternate = argc == 2 && std::strcmp(argv[1], "--alternate") == 0;
  const bool clobber = argc == 2 && std::strcmp(argv[1], "--clobber") == 0;
  const bool boundary = argc == 2 && std::strcmp(argv[1], "--default-limit") == 0;
  const bool wrong_limit = argc == 2 && std::strcmp(argv[1], "--wrong-limit") == 0;
  if (argc != 1 && !alternate && !clobber && !boundary && !wrong_limit) return 2;
  const int initial = alternate ? 1234567 : -99;

  bool pass = true;
  const auto* kernel = reinterpret_cast<const void*>(&empty_kernel);
  {
    const emu::EmptyKernelOccupancyBinding profile(kernel);
    if (boundary || wrong_limit) {
      for (size_t bytes : {default_limit - 1, default_limit, default_limit + 1}) {
        pass &= query(false, 32, 0, initial, false, bytes, wrong_limit);
        pass &= query(true, 32, 0, initial, false, bytes, wrong_limit);
        pass &= query(true, 32, 1, initial, false, bytes, wrong_limit);
      }
      return pass ? 0 : 1;
    }
    for (int threads : {0, 1}) {
      pass &= query(false, threads, 0, initial, clobber);
      pass &= query(true, threads, 0, initial, clobber);
      pass &= query(true, threads, 1, initial, clobber);
    }
  }

  int count = initial;
  pass &= basic(&count, kernel, 1, 0) == cudaErrorNotSupported && count == initial;
  pass &= emu::rt::take_last_error() == cudaErrorNotSupported;
  pass &= with_flags(&count, kernel, 1, 0, 1) == cudaErrorNotSupported && count == initial;
  pass &= emu::rt::take_last_error() == cudaErrorNotSupported;
  return pass ? 0 : 1;
}
#endif
