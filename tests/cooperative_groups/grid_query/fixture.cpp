// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

namespace cg = cooperative_groups;
namespace fixture {
using Grid = cg::grid_group;
using Word = unsigned long long;
static_assert(sizeof(Word) == 8);
static_assert(std::is_same_v<decltype(cg::this_grid()), Grid>);
static_assert(std::is_same_v<decltype(Grid::size()), Word>);
static_assert(std::is_same_v<decltype(Grid::num_threads()), Word>);
static_assert(std::is_same_v<decltype(Grid::num_blocks()), Word>);
static_assert(std::is_same_v<decltype(Grid::block_rank()), Word>);
static_assert(std::is_same_v<decltype(Grid::thread_rank()), Word>);
static_assert(std::is_same_v<decltype(Grid::group_dim()), dim3>);
static_assert(std::is_same_v<decltype(Grid::dim_blocks()), dim3>);
static_assert(std::is_same_v<decltype(Grid::dim_threads()), dim3>);
static_assert(std::is_same_v<decltype(Grid::block_index()), dim3>);
static_assert(std::is_same_v<decltype(Grid::thread_index()), dim3>);

struct Record { Word field[21]; };

__global__ void sweep(Record* records) {
  // Address the output by Cartesian coordinate, independent of both tested ranks.
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
  const unsigned z = blockIdx.z * blockDim.z + threadIdx.z;
  const size_t slot = (static_cast<size_t>(z) * gridDim.y * blockDim.y + y) * gridDim.x * blockDim.x + x;

  const auto group = cg::this_grid();
  const dim3 grid = group.group_dim(), blocks = group.dim_blocks(), threads = group.dim_threads();
  const dim3 block = group.block_index(), thread = group.thread_index();
#ifdef CG_GRID_VALID_FAULT
  const Word valid = true;  // control: claims a cooperative handle
#else
  const Word valid = group.is_valid();
#endif
#ifdef CG_GRID_RANK_FAULT
  // control: interleaves block ranks inside local thread ranks
  const Word local = (static_cast<Word>(threadIdx.z) * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const Word rank = local * group.num_blocks() + group.block_rank();
#else
  const Word rank = group.thread_rank();
#endif
  records[slot] = Record{{valid, group.size(), group.num_threads(), group.num_blocks(),
                          group.block_rank(), rank, grid.x, grid.y, grid.z,
                          blocks.x, blocks.y, blocks.z, threads.x, threads.y, threads.z,
                          block.x, block.y, block.z, thread.x, thread.y, thread.z}};
}
} // namespace fixture

#ifdef __CUDACC__
static void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    exit(1);
  }
}
#define CHECK(call) check_cuda((call), #call)
#endif

int main() {
  using namespace fixture;
  const dim3 grids[] = {{3, 2, 4}, {2, 5, 1}, {1, 3, 2}, {7, 1, 1}};
  const dim3 blocks[] = {{32, 1, 1}, {64, 1, 1}, {96, 1, 1}, {32, 1, 1}};
#ifdef __CUDACC__
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, 0));
  fprintf(stderr, "%s sm_%d%d\n", prop.name, prop.major, prop.minor);
  if (prop.major != 12 || prop.minor != 1) return 2;
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
#endif
  for (unsigned i = 0; i < 4; ++i) {
    const dim3 g = grids[i], b = blocks[i];
    std::vector<Record> rows(g.x * g.y * g.z * b.x * b.y * b.z);
#ifdef __CUDACC__
    Record* device;
    const size_t bytes = rows.size() * sizeof(Record);
    CHECK(cudaMalloc(&device, bytes));
    CHECK(cudaMemset(device, 0xff, bytes));
    sweep<<<g, b>>>(device);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(rows.data(), device, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaFree(device));
#else
    emu::run_grid(g, b, 0, [&] { sweep(rows.data()); });
#endif
    if (fwrite(rows.data(), sizeof(Record), rows.size(), stdout) != rows.size()) return 1;
  }
  return fflush(stdout) ? 1 : 0;
}
