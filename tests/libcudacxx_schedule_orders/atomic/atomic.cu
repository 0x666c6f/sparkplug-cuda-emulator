// SPDX-License-Identifier: Apache-2.0
// cuda::std::atomic, cuda::atomic, cuda::std::atomic_ref, cuda::atomic_ref and cuda::std::atomic_flag in a kernel, at block and
// device scope: the same source for nvcc and for the emulator. No word of the answers depends on the order of threads or blocks.
// atomic IN OUT: IN has one seed word; OUT gets 12 words for each of 4 blocks, then 12 words of the device.
#include <cuda/atomic>
#include <cuda/std/atomic>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <new>
#include <vector>
namespace cs = cuda::std;
constexpr uint32_t kThreads = 256, kBlocks = 4, kBlockWords = 12, kDeviceWords = 12;
using DeviceU64 = cs::atomic<uint64_t>;
using DeviceI32 = cuda::atomic<int32_t, cuda::thread_scope_device>;  // cuda:: for fetch_min and fetch_max

__host__ __device__ inline uint32_t mix(uint32_t seed, uint32_t i) {
  uint32_t x = (seed ^ i) * 0x9E3779B1u;
  x ^= x >> 15;
  x *= 0x85EBCA77u;
  return x ^ (x >> 13);
}

struct Device { DeviceU64 wide; DeviceI32 low, high; uint32_t sum, ors, ands, xors, cas, tickets, flags; };

struct Init { __device__ void operator()(Device* d) const {
  new (&d->wide) DeviceU64(0);
  new (&d->low) DeviceI32(0x7FFFFFFF);
  new (&d->high) DeviceI32(-0x7FFFFFFF - 1);
  d->sum = d->ors = d->xors = d->cas = d->tickets = d->flags = 0;
  d->ands = 0xFFFFFFFFu;
} };

struct Kernel { __device__ void operator()(uint32_t seed, Device* d, uint32_t* out) const {
  __shared__ uint32_t s[8];
  __shared__ cs::atomic_flag flag;
  const uint32_t t = threadIdx.x, blk = blockIdx.x, v = mix(seed, blk * kThreads + t);
  if (t == 0) {
    s[0] = s[2] = s[3] = s[4] = s[5] = s[6] = s[7] = 0;
    s[1] = 0xFFFFFFFFu;
    new (&flag) cs::atomic_flag();
    flag.clear(cs::memory_order_relaxed);
  }
  __syncthreads();
  // block scope
  cuda::atomic_ref<uint32_t, cuda::thread_scope_block> add(s[0]), ands(s[1]), ors(s[2]), xors(s[3]), tickets(s[4]), top(s[5]);
  cs::atomic_ref<uint32_t> cas(s[6]), flags(s[7]);
  add.fetch_add(v, cs::memory_order_relaxed);
  ands.fetch_and(v | 0x01010101u);
  ors.fetch_or(v & 0x10204080u);
  xors.fetch_xor(v);
#ifdef FAULT_NEW_VALUE  // fetch_add taken for the new value, not the old one: the highest ticket is 256
  const uint32_t ticket = tickets.fetch_add(1, cs::memory_order_acq_rel) + 1;
#else
  const uint32_t ticket = tickets.fetch_add(1, cs::memory_order_acq_rel);  // the tickets are 0 to 255 in some order
#endif
  top.fetch_max(ticket);
  uint32_t seen = cas.load(cs::memory_order_relaxed);
  while (!cas.compare_exchange_weak(seen, seen + (v >> 8), cs::memory_order_acq_rel, cs::memory_order_relaxed)) {}
  if (!flag.test_and_set(cs::memory_order_acquire)) flags.fetch_add(1);  // one thread sees the flag clear
  // device scope
  cuda::atomic_ref<uint32_t, cuda::thread_scope_device> dsum(d->sum), dand(d->ands), dor(d->ors), dxor(d->xors), dcas(d->cas), dtickets(d->tickets);
  dsum.fetch_add(v ^ blk);
  dand.fetch_and(v | 0x02040810u);
  dor.fetch_or(v & 0x01100110u);
  dxor.fetch_xor(v + blk);
  d->wide.fetch_add(uint64_t(v) << (t & 7));
  d->low.fetch_min(int32_t(v));
  d->high.fetch_max(int32_t(v));
  dtickets.fetch_add(1);  // 1024 tickets
  uint32_t dseen = dcas.load();
  while (!dcas.compare_exchange_strong(dseen, dseen + mix(v, 1))) {}
  __syncthreads();
  if (t == 0) {
    uint32_t* o = out + kBlockWords * blk;
    o[0] = add.load(); o[1] = ands.load(); o[2] = ors.load(); o[3] = xors.load(); o[4] = tickets.load(); o[5] = top.load();
    o[6] = cas.load(); o[7] = flags.load(); o[8] = flag.test(); o[9] = tickets.exchange(7); o[10] = tickets.load();
    uint32_t want = 7; o[11] = tickets.compare_exchange_strong(want, 9) ? tickets.load() : 0xDEADu;
  }
} };

struct Last { __device__ void operator()(Device* d, uint32_t* out) const {
  uint32_t* o = out + kBlockWords * kBlocks;
  const uint64_t wide = d->wide.load();
  o[0] = d->sum; o[1] = d->ands; o[2] = d->ors; o[3] = d->xors; o[4] = d->cas; o[5] = d->tickets;
  o[6] = uint32_t(wide); o[7] = uint32_t(wide >> 32); o[8] = uint32_t(d->low.load()); o[9] = uint32_t(d->high.load());
  o[10] = d->wide.is_lock_free(); o[11] = d->low.exchange(5) ^ uint32_t(d->low.fetch_sub(2)) ^ uint32_t(d->low.load());
} };

int main(int argc, char** argv) {
  if (argc != 3) return 1;
  constexpr uint32_t words = kBlockWords * kBlocks + kDeviceWords;
  uint32_t seed, *out;
  Device* d;
  std::vector<uint32_t> h(words);
  FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb");
  if (!from || !to || std::fread(&seed, 4, 1, from) != 1 || cudaMalloc(&d, sizeof(Device)) || cudaMalloc(&out, words * 4) || cudaMemset(out, 0xC3, words * 4)) return 1;
  cuda::stream stream{cuda::devices[0]};
  cuda::launch(stream, cuda::make_config(cuda::block_dims<1>(), cuda::grid_dims(1)), Init{}, d);
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, seed, d, out);
  cuda::launch(stream, cuda::make_config(cuda::block_dims<1>(), cuda::grid_dims(1)), Last{}, d, out);
  stream.sync();
  if ( cudaMemcpy(h.data(), out, words * 4, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 4, words, to) != words) return 1;
  return std::fclose(to);
}
