// SPDX-License-Identifier: Apache-2.0
// A cluster-wide inclusive scan through distributed shared memory: each block scans its 128 words in shared memory
// (Hillis-Steele, with __syncthreads), publishes its total, and after cluster.sync() rank r adds the totals of ranks
// 0 .. r-1, read in rank order through cluster.map_shared_rank, both as wrapping 32-bit integers and as floats added
// left to right, so every result is bit-exact. Cluster sizes 2, 4, 8 and 12 (non-portable), 2 clusters each.
// The control --inclusive also adds the block's own total.
#include "launch.h"

namespace cg = cooperative_groups;
SAMPLE_SHARED(uint32_t, part)

constexpr unsigned kThreads = 128;

__global__ void cluster_scan(uint32_t* out, const uint32_t* in, int inclusive) {
  extern __shared__ uint32_t part[];  // [0, 128) the scan, [128] the integer total, [129] the float total
  float* const ftotal = reinterpret_cast<float*>(part + kThreads + 1);
  cg::cluster_group cluster = cg::this_cluster();
  const unsigned t = threadIdx.x, rank = cluster.block_rank();
  const uint32_t v = in[blockIdx.x * kThreads + t];
  part[t] = v;
  __syncthreads();
  for (unsigned d = 1; d < kThreads; d *= 2) {
    const uint32_t add = t >= d ? part[t - d] : 0u;
    __syncthreads();
    part[t] += add;
    __syncthreads();
  }
  if (t == kThreads - 1) part[kThreads] = part[t], *ftotal = static_cast<float>(part[t]) * 0.001f;
  cluster.sync();
  uint32_t before = 0;
  float fbefore = 0.0f;
  const unsigned upto = rank + (inclusive ? 1u : 0u);
  for (unsigned r = 0; r < upto; ++r) {
    before += *cluster.map_shared_rank(part + kThreads, int(r));
    fbefore += *cluster.map_shared_rank(ftotal, int(r));
  }
  out[blockIdx.x * (kThreads + 1) + t] = before + part[t];
  if (t == 0) out[blockIdx.x * (kThreads + 1) + kThreads] = __float_as_uint(fbefore);
  cluster.sync();  // no block leaves while another may still read its totals
}

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

int main(int argc, char** argv) {
  bool capture = false, inclusive = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) capture = true;
    else if (!inclusive && std::strcmp(argv[i], "--inclusive") == 0) inclusive = true;
    else return 2;
  }
  sample::identify();
  unsigned moved = 0, checked = 0;
  for (const unsigned size : {2u, 4u, 8u, 12u}) {
    const unsigned blocks = 2 * size, stride = kThreads + 1;
    std::vector<uint32_t> in(blocks * kThreads);
    uint32_t x = 0x9E3779B9u ^ size;
    for (uint32_t& v : in) x = x * 1664525u + 1013904223u, v = x >> (x & 7u);  // some sums wrap
    const std::vector<uint32_t> out = sample::launch(part_region, cluster_scan, dim3(blocks), dim3(size), kThreads,
                                                     (kThreads + 2) * sizeof(uint32_t), size_t(blocks) * stride, in,
                                                     inclusive ? 1 : 0);
    const auto expect = [&](bool incl) {
      std::vector<uint32_t> r(blocks * stride), total(blocks);
      std::vector<float> ftotal(blocks);
      for (unsigned b = 0; b < blocks; ++b) {
        uint32_t s = 0;
        for (unsigned t = 0; t < kThreads; ++t) s += in[b * kThreads + t], r[b * stride + t] = s;
        total[b] = s;
        volatile float f = static_cast<float>(s) * 0.001f;
        ftotal[b] = f;
      }
      for (unsigned b = 0; b < blocks; ++b) {
        const unsigned rank = b % size, first = b - rank;
        uint32_t before = 0;
        volatile float fbefore = 0.0f;
        for (unsigned q = 0; q < rank + (incl ? 1u : 0u); ++q) before += total[first + q], fbefore = fbefore + ftotal[first + q];
        for (unsigned t = 0; t < kThreads; ++t) r[b * stride + t] += before;
        r[b * stride + kThreads] = bits(fbefore);
      }
      return r;
    };
    const std::vector<uint32_t> want = expect(inclusive), meant = expect(false);
    if (capture) {
      for (unsigned b = 0; b < blocks; ++b) {
        std::printf("SCAN %s %u %u", inclusive ? "inclusive" : "exclusive", size, b);
        for (unsigned t = 15; t < kThreads; t += 16) std::printf(" %08x", out[b * stride + t]);
        std::printf(" f=%08x\n", out[b * stride + kThreads]);
      }
    }
    for (size_t i = 0; i < out.size(); ++i) {
      ++checked;
      if (out[i] != want[i]) {
        std::fprintf(stderr, "ERROR cluster size %u word %zu is %08x, not %08x\n", size, i, out[i], want[i]);
        return 2;
      }
      moved += out[i] != meant[i];
    }
  }
  if (inclusive) {
    std::fprintf(stderr, "FAIL: %u of %u words differ from the intended scan\n", moved, checked);
    return moved ? 1 : 2;
  }
  sample::checked();
  std::printf("cluster_dsmem_sample_scan: an inclusive scan across the blocks of clusters of 2, 4, 8 and 12, %u words "
              "with float prefixes bit-exact\n", checked);
  return 0;
}
