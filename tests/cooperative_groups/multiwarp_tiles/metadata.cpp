// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <array>
#include <cstdio>
#include <string_view>
#include <vector>

namespace cg = cooperative_groups;

template <class Tile>
std::array<unsigned, 4> metadata(const Tile& tile) {
  return {tile.size(), tile.thread_rank(), tile.meta_group_rank(), tile.meta_group_size()};
}

int main(int argc, char** argv) {
  alignas(128) static unsigned char shared[8192];
  emu::shared_region(shared, sizeof shared);
  const std::string_view mode = argc > 1 ? argv[1] : "";
  if (mode == "dynamic64") {
    emu::run_grid(dim3(1), dim3(256), 0, [] {
      (void)cooperative_groups::tiled_partition(cooperative_groups::this_thread_block(), 64);
    });
    return 0;
  }
  if (mode == "ragged" || mode == "equal") {
    const unsigned size = mode == "ragged" ? 160 : 128;
    emu::run_grid(dim3(1), dim3(size), 0, [] {
      (void)cg::tiled_partition<128>(cg::this_thread_block());
    });
    return 0;
  }

  if (mode == "shfl") {
    emu::run_grid(dim3(1), dim3(256), 0, [&] {
      const auto tile = cg::tiled_partition<64>(cg::this_thread_block());
      (void)tile.shfl(1u, 64);
    });
    return 0;
  }

  using Record = std::array<std::array<unsigned, 4>, 3>;
  static_assert(sizeof(Record) == 12 * sizeof(unsigned));
  for (const unsigned block : {256u, 384u}) {
    std::vector<Record> rows(2 * block);
    emu::run_grid(dim3(2), dim3(block), 0, [&] {
      auto parent = cg::this_thread_block();
      auto direct64 = cg::tiled_partition<64>(parent);
      auto root = cg::tiled_partition<128>(parent);
      auto nested = cg::tiled_partition<64>(root);
      static_assert(std::is_same_v<decltype(nested), cg::thread_block_tile<64, decltype(root)>>);
      static_assert(!std::is_convertible_v<decltype(nested), cg::thread_group>);
      const cg::thread_block_tile<64> erased = nested;
      auto nested_record = metadata(nested);
      if (metadata(erased) != nested_record) emu::stop("erased multi-warp metadata differs");
      if (mode == "bad-rank" && threadIdx.x == 128) nested_record[2] = 2;
      rows[blockIdx.x * block + threadIdx.x] = {metadata(direct64), metadata(root), nested_record};
    });
    if (std::fwrite(rows.data(), sizeof(Record), rows.size(), stdout) != rows.size()) return 1;
  }
  return std::fflush(stdout) != 0;
}
