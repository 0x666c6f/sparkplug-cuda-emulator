// SPDX-License-Identifier: Apache-2.0
// One rejected form per build: FORM selects the operation, PAIR the type.
// CUDA 13.5 (nvcc for sm_121a) rejects all 16 with "Type is not
// compatible with device shuffle"; ACCEPTED builds the scalar controls.
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cooperative_groups/scan.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace cg = cooperative_groups;

#ifdef ACCEPTED
__device__ void controls(__half* h, __nv_bfloat16* b) {
  const auto tile = cg::tiled_partition<8>(cg::this_thread_block());
  const auto group = cg::coalesced_threads();
  h[0] = tile.shfl(h[0], 0);
  h[1] = cg::reduce(group, h[1], cg::plus<__half>());
  b[0] = group.shfl(b[0], 0);
  b[1] = cg::inclusive_scan(tile, b[1], cg::plus<__nv_bfloat16>());
}
#else
#if PAIR == 0
using Pair = __half2;
#else
using Pair = __nv_bfloat162;
#endif
__device__ Pair form(Pair v) {
  const auto tile = cg::tiled_partition<8>(cg::this_thread_block());
  const auto group = cg::coalesced_threads();
#if FORM == 0
  return tile.shfl(v, 0);
#elif FORM == 1
  return group.shfl(v, 0);
#elif FORM == 2
  return cg::reduce(tile, v, cg::plus<Pair>());
#elif FORM == 3
  return cg::reduce(group, v, cg::plus<Pair>());
#elif FORM == 4
  return cg::inclusive_scan(tile, v, cg::plus<Pair>());
#elif FORM == 5
  return cg::inclusive_scan(group, v, cg::plus<Pair>());
#elif FORM == 6
  return cg::exclusive_scan(tile, v, cg::plus<Pair>());
#else
  return cg::exclusive_scan(group, v, cg::plus<Pair>());
#endif
}
#endif
