// SPDX-License-Identifier: Apache-2.0
// A cluster-wide reduction through distributed shared memory: each block of 128 threads reduces 128 floats and
// 128 ints in its shared memory with a tree, then the cluster reduces the block results with a tree over ranks: in
// round s (1, 2, 4, ...), rank r with r % 2s == 0 adds the result of rank r + s through cluster.map_shared_rank,
// and cluster.sync() ends the round. The order of every float addition is fixed, so the sums are bit-exact.
// Cluster sizes 2, 3, 4, 8 and 12 (non-portable), 2 clusters each. The control stops one round early.
#include "launch.h"

namespace cg = cooperative_groups;
SAMPLE_SHARED(float, red)

constexpr unsigned kThreads = 128;

__global__ void cluster_reduce(uint32_t* out, const float* in, int shift) {
  extern __shared__ float red[];
  int* const ired = reinterpret_cast<int*>(red + kThreads);
  cg::cluster_group cluster = cg::this_cluster();
  const unsigned t = threadIdx.x, rank = cluster.block_rank(), size = cluster.num_blocks();
  const float v = in[blockIdx.x * kThreads + t];
  red[t] = v;
  ired[t] = static_cast<int>(v * 16.0f);
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride; stride /= 2) {
    if (t < stride) red[t] += red[t + stride], ired[t] += ired[t + stride];
    __syncthreads();
  }
  if (t == 0) out[blockIdx.x * 4 + 0] = __float_as_uint(red[0]), out[blockIdx.x * 4 + 1] = uint32_t(ired[0]);
  cluster.sync();
  for (unsigned s = 1; s < size; s *= 2) {
    if (shift && 2 * s >= size) break;
    const unsigned partner = rank + s;
    if (t == 0 && rank % (2 * s) == 0 && partner < size) {
      red[0] += *cluster.map_shared_rank(red, int(partner));
      ired[0] += *cluster.map_shared_rank(ired, int(partner));
    }
    cluster.sync();
  }
  if (t == 0) out[blockIdx.x * 4 + 2] = __float_as_uint(red[0]), out[blockIdx.x * 4 + 3] = uint32_t(ired[0]);
  cluster.sync();  // no block leaves while another may still read its memory
}

float as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

int main(int argc, char** argv) {
  bool capture = false, shifted = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) capture = true;
    else if (!shifted && std::strcmp(argv[i], "--shifted") == 0) shifted = true;
    else return 2;
  }
  sample::identify();
  unsigned moved = 0, checked = 0;
  for (const unsigned size : {2u, 3u, 4u, 8u, 12u}) {
    const unsigned blocks = 2 * size;
    std::vector<float> in(blocks * kThreads);
    uint32_t x = 0x2545F491u * size;
    for (float& v : in) {  // magnitudes from 2^-12 to 2^11 and both signs, so the order of addition matters
      x = x * 1664525u + 1013904223u;
      v = as_float((x & 0x807FFFFFu) | ((115u + (x >> 27) % 24u) << 23));
    }
    const std::vector<uint32_t> out = sample::launch(red_region, cluster_reduce, dim3(blocks), dim3(size), kThreads,
                                                     2 * kThreads * sizeof(float), size_t(blocks) * 4, in, shifted ? 1 : 0);
    // The same additions in the same order on the host.
    const auto reduce = [&](int sh) {
      std::vector<float> f(blocks);
      std::vector<int> n(blocks);
      std::vector<uint32_t> r(blocks * 4);
      for (unsigned b = 0; b < blocks; ++b) {
        std::vector<float> a(in.begin() + b * kThreads, in.begin() + (b + 1) * kThreads);
        std::vector<int> c(kThreads);
        for (unsigned t = 0; t < kThreads; ++t) c[t] = static_cast<int>(a[t] * 16.0f);
        for (unsigned stride = kThreads / 2; stride; stride /= 2)
          for (unsigned t = 0; t < stride; ++t) {
            volatile float s = a[t] + a[t + stride];
            a[t] = s, c[t] += c[t + stride];
          }
        f[b] = a[0], n[b] = c[0];
        r[b * 4] = bits(a[0]), r[b * 4 + 1] = uint32_t(c[0]);
      }
      for (unsigned base = 0; base < blocks; base += size)
        for (unsigned s = 1; s < size && !(sh && 2 * s >= size); s *= 2)
          for (unsigned rank = 0; rank < size; rank += 2 * s)
            if (rank + s < size) {
              volatile float s2 = f[base + rank] + f[base + rank + s];
              f[base + rank] = s2, n[base + rank] += n[base + rank + s];
            }
      for (unsigned b = 0; b < blocks; ++b) r[b * 4 + 2] = bits(f[b]), r[b * 4 + 3] = uint32_t(n[b]);
      return r;
    };
    const std::vector<uint32_t> want = reduce(shifted ? 1 : 0), meant = reduce(0);
    if (capture) {
      std::printf("REDUCE %s %u", shifted ? "shifted" : "boundary", size);
      for (const uint32_t w : out) std::printf(" %08x", w);
      std::putchar('\n');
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
  if (shifted) {
    std::fprintf(stderr, "FAIL: %u of %u words differ from the intended reduction\n", moved, checked);
    return moved ? 1 : 2;
  }
  sample::checked();
  std::printf("cluster_dsmem_sample_reduce: block and cluster sums of floats and ints for cluster sizes 2, 3, 4, 8 and 12, "
              "%u words bit-exact\n", checked);
  return 0;
}
