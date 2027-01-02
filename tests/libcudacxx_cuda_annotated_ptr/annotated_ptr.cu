// SPDX-License-Identifier: Apache-2.0
// <cuda/annotated_ptr> in a kernel: loads and stores through cuda::annotated_ptr with each property (global, normal, streaming,
// persisting, a runtime access_property from a fraction and from a range, shared), its operators and conversions,
// associate_access_property, apply_access_property, and the four memcpy_async overloads that take one. The same source for nvcc and
// for the emulator.
// annotated_ptr IN OUT: IN has 2,048 rows of 8 words of 4 bytes; OUT gets 24 words of 4 bytes for each row.
#include <cooperative_groups.h>
#include <cuda/access_property>
#include <cuda/annotated_ptr>
#include <cuda/barrier>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std; using ap = cuda::access_property; template <class P> using in_ptr = cuda::annotated_ptr<const uint32_t, P>;
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
struct Kernel { __device__ void operator()(const uint32_t* in, uint32_t* out) const {
  __shared__ uint32_t sh[kThreads * 8], copy[kThreads * 8], copy2[kThreads * 8], whole[kThreads * 8], whole2[kThreads * 8];
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  const uint32_t t = threadIdx.x, r = blockIdx.x * blockDim.x + t; const uint32_t* base = in + 8 * r; uint32_t* o = out + 24 * r;
  if (t == 0) init(&bar, blockDim.x);
  __syncthreads();
  const in_ptr<ap::persisting> p(base); const in_ptr<ap::streaming> q(base); const in_ptr<ap::normal> n(base); const in_ptr<ap::global> g(base);
  const in_ptr<ap> wf(base, ap(ap::normal{}, float(base[0] % 16 + 1) / 16.0f)); const in_ptr<ap> wr(base, ap(const_cast<uint32_t*>(base), 32, 32, ap::persisting{}));
  o[0] = p[0]; o[1] = q[1]; o[2] = n[2]; o[3] = g[3]; o[4] = wf[4]; o[5] = wr[5]; o[6] = *in_ptr<ap::streaming>(base + 6);
  o[7] = uint32_t(in_ptr<ap::persisting>(base + 5) - p);
  o[8] = uint32_t(bool(p)) | uint32_t(p.get() == base) << 1 | uint32_t(p.operator->() == base) << 2 | uint32_t(cuda::associate_access_property(base, ap::persisting{}) == base) << 3;
  const in_ptr<ap> c(p); o[9] = c[7];  // a property known at compile time becomes one at run time
  cuda::apply_access_property(base, 32, ap::normal{}); cuda::apply_access_property(base, 32, ap::persisting{}); o[10] = base[1];
  const cuda::annotated_ptr<uint32_t, ap::shared> s(sh + 8 * t);
  for (int k = 0; k < 8; ++k) s[k] = base[k] ^ 0xA5A5A5A5u;
  __syncthreads();
  o[11] = cuda::annotated_ptr<uint32_t, ap::shared>(sh + 8 * ((t + 1) % kThreads))[2];
  // memcpy_async: from an annotated source, and from one to an annotated shared destination, by each thread and by the block
  cuda::memcpy_async(copy + 8 * t, wf, cuda::aligned_size_t<16>(32), bar);
  cuda::memcpy_async(cuda::annotated_ptr<uint32_t, ap::shared>(copy2 + 8 * t), q, cuda::aligned_size_t<16>(32), bar);
  const auto block = cooperative_groups::this_thread_block(); const uint32_t* mine = in + 8 * kThreads * blockIdx.x;
  cuda::memcpy_async(block, whole, in_ptr<ap::streaming>(mine), cuda::aligned_size_t<16>(sizeof(whole)), bar);
  cuda::memcpy_async(block, cuda::annotated_ptr<uint32_t, ap::shared>(whole2), in_ptr<ap::persisting>(mine), cuda::aligned_size_t<16>(sizeof(whole2)), bar);
  bar.arrive_and_wait();
#ifdef FAULT_NEIGHBOUR  // the words of the next thread where those of this one were copied
  o[12] = copy[8 * ((t + 1) % kThreads) + 3];
#else
  o[12] = copy[8 * t + 3];
#endif
  o[13] = copy2[8 * t + 4]; o[14] = whole[(8 * t + 61) % (8 * kThreads)]; o[15] = whole2[(8 * t + 1000) % (8 * kThreads)];
  const cuda::annotated_ptr<uint32_t, ap::streaming> d(o + 16);  // stores through an annotated pointer
  for (int k = 0; k < 8; ++k) d[k] = base[7 - k] * 2654435761u;
} };
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint32_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint32_t> h(kRows * 24);
  if (!from || !to || std::fread(h.data(), 4, kRows * 8, from) != kRows * 8 || cudaMalloc(&in, kRows * 32) || cudaMalloc(&out, kRows * 96) || cudaMemcpy(in, h.data(), kRows * 32, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 96)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint32_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 96, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 4, kRows * 24, to) != kRows * 24) return 1;
  return std::fclose(to);
}
