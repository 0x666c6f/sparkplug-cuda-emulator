// SPDX-License-Identifier: Apache-2.0
// The kernels of kernels.h on the emulator, for check.py.
//   check run [SEED]   the bytes of every result
//   check names        "bytes name" of each
//   check stop X       what must stop: a part by its name
#include <stdio.h>
#include <stdlib.h>

#include <string>

#include "cuda_runtime.h"
#include "cuda_builtins.h"

static bool names_only;
static void* memory(size_t bytes) { return aligned_alloc(64, (bytes + 63) / 64 * 64); }
static void result(const char* name, const void* words, size_t bytes) {
  if (names_only) printf("%zu %s\n", bytes, name);
  else fwrite(words, 1, bytes, stdout);
}
#define PLAIN(...) __VA_ARGS__
#define LAUNCH(KERNEL, BLOCKS, THREADS, ARGUMENTS) \
  if (!names_only) emu::run_grid({BLOCKS, 1, 1}, {THREADS, 1, 1}, 0, [&] { PLAIN KERNEL ARGUMENTS; })
#include "all.h"

alignas(64) static char shared_memory[1 << 14];

static int stops(const std::string& what) {
  alignas(64) static float memory_of[1024];
  const auto warp = [](auto&& body) { emu::run_grid({1, 1, 1}, {32, 1, 1}, 0, body); };
  typedef fragment<accumulator, 16, 16, 16, float> C;
  typedef fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> A;
  typedef fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major> B;
  const float* p = memory_of;
  if (what == "host") { C c; load_matrix_sync(c, p, 16, mem_row_major); }
  if (what == "host_product") { A a = {}; B b = {}; C c = {}; mma_sync(c, a, b, c); }
  if (what == "null") warp([&] { C c; load_matrix_sync(c, (const float*)nullptr, 16, mem_row_major); });
  if (what == "address") warp([&] { C c; load_matrix_sync(c, p + 1, 16, mem_row_major); });
  if (what == "bytes_stride") warp([&] { fragment<matrix_a, 16, 16, 16, unsigned char, row_major> a; load_matrix_sync(a, (const unsigned char*)p, 18); });
  if (what == "short_cut") warp([&] { C c = {}; store_matrix_sync(memory_of, c, 13, mem_row_major); });
  if (what == "short") warp([&] { C c = {}; store_matrix_sync(memory_of, c, 12, mem_col_major); });
  if (what == "other_address") warp([&] { C c; load_matrix_sync(c, p + 32 * (threadIdx.x / 16), 16, mem_row_major); });
  if (what == "other_stride") warp([&] { C c = {}; store_matrix_sync(memory_of, c, threadIdx.x == 3 ? 32 : 16, mem_row_major); });
  if (what == "other_layout") warp([&] { C c; load_matrix_sync(c, p, 16, threadIdx.x == 3 ? mem_row_major : mem_col_major); });
  if (what == "other_saturation") warp([&] {
    fragment<matrix_a, 16, 16, 16, signed char, row_major> a = {};
    fragment<matrix_b, 16, 16, 16, signed char, col_major> b = {};
    fragment<accumulator, 16, 16, 16, int> c = {};
    mma_sync(c, a, b, c, threadIdx.x > 4);
  });
  if (what == "absent") warp([&] { A a = {}; B b = {}; C c = {}; if (threadIdx.x != 31) mma_sync(c, a, b, c); });
  if (what == "absent_load") warp([&] { C c; if (threadIdx.x != 31) load_matrix_sync(c, p, 16, mem_row_major); });
  return 0;
}

// The fragments that CUDA has, and no other: counted over all uses, types, layouts and shapes of its tables.
constexpr int fragments() {
  int count = 0;
  for (const char use : {'a', 'b', 'c'})
    for (const int m : {8, 16, 32})
      for (const int n : {8, 16, 32})
        for (const int k : {4, 8, 16, 32, 128})
          for (int t = 1; t <= int(emu::mma::Type::ue4m3); t++)
            for (const int rows : {-1, 0, 1}) count += emu::wmma::Tile{use, m, n, k, emu::mma::Type(t)}.elements(rows) != 0;
  return count;
}
static_assert(fragments() == 75, "CUDA 13.5 has 75 fragments");

int main(int argc, char** argv) {
  emu::shared_region(shared_memory, sizeof shared_memory);
  const std::string what = argc > 1 ? argv[1] : "";
  if (what == "stop" && argc == 3) return stops(argv[2]);
  names_only = what == "names";
  if (what != "run" && !names_only) return 2;
  run_all(argc > 2 ? strtoull(argv[2], nullptr, 10) : 0);
  return 0;
}
