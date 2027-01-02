// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cg = cooperative_groups;
using Word = unsigned long long;
using Value = long long;
static_assert(sizeof(Value) == sizeof(Word));

template <class To, class From>
__device__ To bits(From value) {
  static_assert(sizeof(To) == sizeof(From));
  To result;
  memcpy(&result, &value, sizeof result);
  return result;
}
constexpr unsigned blocks = 4;
constexpr unsigned lanes = 32;
constexpr unsigned width = 4;
struct Record {
  std::uint32_t before;
  std::uint32_t after;
  Word value;
};
static_assert(sizeof(Record) == 16 && sizeof(Word) == 8);

enum class Mode { nominal, signed_order, upper_only, lower_only };

#ifndef __CUDACC__
template <unsigned Shift>
struct WordOnlyMinimum {
  __device__ Word operator()(Word left, Word right) const {
    const auto left_word = static_cast<std::uint32_t>(left >> Shift);
    const auto right_word = static_cast<std::uint32_t>(right >> Shift);
    return right_word < left_word ? right : left;
  }
};
#endif

__global__ void sweep(Record* records, Mode mode) {
  const auto tile = cg::tiled_partition<width>(cg::this_thread_block());
  if (tile.meta_group_rank() != 0) return;

  constexpr Word operands[blocks][width] = {
    {0x0000000200000001ull, 0x00000001fffffffeull, 0x8000000000000011ull, 0xffffffffffffffffull},
    {0x8000000100000005ull, 0x8000000100000002ull, 0xc000000000000000ull, 0x8000000200000000ull},
    {0x7fffffffffffffffull, 0x8000000000000001ull, 0x0000000400000003ull, 0x8000000000000000ull},
    {0x0000000500000003ull, 0x0000000500000001ull, 0x0000000600000000ull, 0x7fffffffffffffffull},
  };
  const unsigned block = blockIdx.x;
  const Word operand = operands[block][tile.thread_rank()];
  auto& value = records[block * lanes + threadIdx.x].value;
#ifndef __CUDACC__
  if (block == 3 && mode == Mode::upper_only) {
    // When projected words tie, keep the first candidate in rank zero's reduction.
    value = tile.shfl(cg::reduce(tile, operand, WordOnlyMinimum<32>{}), 0);
    return;
  }
  if (block == 3 && mode == Mode::lower_only) {
    value = tile.shfl(cg::reduce(tile, operand, WordOnlyMinimum<0>{}), 0);
    return;
  }
#endif
  value = mode == Mode::signed_order
      ? bits<Word>(cg::reduce(tile, bits<Value>(operand), cg::less<Value>{}))
      : cg::reduce(tile, operand, cg::less<Word>{});
}

#ifdef __CUDACC__
static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
#endif

int main(int argc, char** argv) {
  if (argc > 2) return 2;
  Mode mode = argc == 2 ? Mode::signed_order : Mode::nominal;
#ifndef __CUDACC__
  if (argc == 2 && std::strcmp(argv[1], "upper-only") == 0) mode = Mode::upper_only;
  if (argc == 2 && std::strcmp(argv[1], "lower-only") == 0) mode = Mode::lower_only;
#endif
  Record records[blocks * lanes];
  for (unsigned i = 0; i < blocks * lanes; ++i)
    records[i] = {0x527a0000u + i, 0xb10c0000u + i, 0xd4a0000020000000ull + i};

#ifdef __CUDACC__
  Record* device;
  check(cudaMalloc(&device, sizeof records));
  check(cudaMemcpy(device, records, sizeof records, cudaMemcpyHostToDevice));
  sweep<<<blocks, lanes>>>(device, mode);
  check(cudaGetLastError());
  check(cudaMemcpy(records, device, sizeof records, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, lanes, 0, [&] { sweep(records, mode); });
#endif
  return std::fwrite(records, sizeof records, 1, stdout) == 1 && !std::fflush(stdout) ? 0 : 1;
}
