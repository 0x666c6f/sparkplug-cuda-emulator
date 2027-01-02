// SPDX-License-Identifier: Apache-2.0
// Ordered ld and st, and the FP16, BF16 and FP32 add of atom and red, on .shared::cluster through mapa addresses,
// across the 4 ranks of 2 clusters. nvcc builds the inline PTX for a GB10; the host compiler builds the same steps on
// the emulator's engine (emu/ptx_dsmem.h). Each block of 32 threads:
//   loads from rank r+1:   ld.relaxed and ld.acquire .u32 at each of .cta, .cluster, .gpu and .sys, and u8, s8, b16,
//                          s16, u64, f64, f32, b128, v2.u32, v4.u32, v2.u64, v4.u16, v4.u8, v2.u8, v2.s8 and v2.s16;
//   stores to rank r+2:    st.relaxed and st.release .u32 at the 4 scopes, and u8, s8, b16, b64, b128, v2.u32,
//                          v4.u16, v4.u8, v4.u32, v2.u64, v4.b16, v2.b16 and v2.u8;
//   a message to rank r+1: a payload with st.relaxed.cluster, then a flag with st.release.cluster, which the thread of
//                          the same number there waits for with ld.acquire.cluster before it loads the payload;
//   atom and red .add:     .noftz.f16, .noftz.bf16 and .f32 on rank r+3, and .noftz.f16x2 and .noftz.bf16x2 on the
//                          block's own shared memory, by mapa and by cvta, 6 forms of each type, on slots of the
//                          thread's own that hold zeros, subnormals, infinities and NaNs with payloads; 4 more on its
//                          own block;
//   counters:              every thread of the cluster adds FP16, BF16 and FP32 numbers to counters of rank 0, and
//                          the threads of each block add pairs to its own, with sums that are exact in any order.
// It prints what each thread loaded and got back, then each block's shared memory. --wrong-rank loads from r+3;
// --wrong-order loads the payload of the message before the producer has stored it; --remote-pair adds a pair of
// each type on rank r+1, which a GB10 adds as an integer and the emulator refuses; --v8-load and --v8-store add an
// ld and an st .v8, which ptxas 13.5 builds as an access of element 0 alone, and the emulator refuses (README.md).
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"
#include "ptx_dsmem.h"
#include "ptx_inline.h"
#define KERNEL
#else
#include <cuda_runtime.h>
#define KERNEL __global__
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr unsigned kRanks = 4, kBlocks = 8, kThreads = 32;
// Byte offsets in each block's shared memory.
constexpr unsigned kStore = 2048, kMail = 6144, kFp = 7168, kRed = 12288, kWords = 12352 / 4;
constexpr unsigned kFpSlot = 160;                  // bytes of FP slots for each thread
constexpr unsigned kLoads = 37, kMailWords = 5, kFpOps = 34;
constexpr unsigned kRecord = kLoads + kMailWords + kFpOps;
constexpr unsigned kOut = kWords + kThreads * kRecord;

#ifdef __CUDACC__
extern __shared__ __align__(16) uint32_t smem[];
#else
alignas(128) thread_local uint32_t smem[8192];
void region() { emu::shared_region(smem, sizeof smem); }
#endif

__host__ __device__ uint32_t init_word(unsigned cluster, unsigned rank, unsigned w) {
  return (0x9E3779B9u * (w + 1u)) ^ (rank << 24) ^ (cluster << 28) ^ 0x00A50000u ^ (w << 7);
}
__host__ __device__ uint32_t arg32(unsigned rank, unsigned t, unsigned i) {
  return (0x01234567u * (t + 1u)) ^ (i << 20) ^ (rank << 28) ^ (0x89ABCDEFu >> (i % 7u));
}
__host__ __device__ uint64_t arg64(unsigned rank, unsigned t, unsigned i) {
  return (uint64_t(arg32(rank, t, i)) << 32) ^ arg32(rank, t + 11u, i + 3u) ^ (uint64_t(i) << 61);
}

// Zeros, subnormals, the smallest and largest normal numbers, infinities, quiet and signaling NaNs with payloads of
// both signs, numbers whose sum rounds to even or overflows, and plain ones.
__device__ const uint16_t kF16[32] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF, 0x7C00,
                                      0xFC00, 0x7E00, 0xFE00, 0x7C01, 0x7D55, 0xFF12, 0x3555, 0x1400, 0x0200, 0x3C01, 0x4000,
                                      0x5640, 0x7800, 0x0002, 0x83FF, 0xC500, 0x2E66, 0x6BFF, 0x7BFE, 0x3E00, 0xB800};
__device__ const uint16_t kBF16[32] = {0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x7F80,
                                       0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0x7FA5, 0xFFD2, 0x3EAB, 0x3C00, 0x0040, 0x3F81, 0x4000,
                                       0x4B00, 0x7F00, 0x0002, 0x807F, 0xC0A0, 0x3DCD, 0x4D7F, 0x7F7E, 0x3FC0, 0xBF00};
__device__ const uint32_t kF32[32] = {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007FFFFFu, 0x00800000u, 0x3F800000u,
                                      0xBF800000u, 0x7F7FFFFFu, 0xFF7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00000u,
                                      0x7F800001u, 0x7FA55555u, 0xFFD12345u, 0x3EAAAAABu, 0x33800000u, 0x00400000u, 0x3F800001u,
                                      0x40000000u, 0x4B000000u, 0x7F000000u, 0x00000002u, 0x807FFFFFu, 0xC0A00000u, 0x3DCCCCCDu,
                                      0x4CFFFFFFu, 0x7F7FFFFEu, 0x3FC00000u, 0xBF000000u};

// The first value of FP slot k of thread t of a block, and what that thread adds to slot k on the rank it aims at.
__device__ uint32_t fp_value(unsigned kind, unsigned i) {
  const unsigned j = (i * 13u + 5u) % 32u;
  switch (kind) {
    case 0: return kF16[i % 32u];
    case 1: return kBF16[i % 32u];
    case 2: return uint32_t(kF16[j]) << 16 | kF16[i % 32u];
    case 3: return uint32_t(kBF16[j]) << 16 | kBF16[i % 32u];
    default: return kF32[i % 32u];
  }
}
__device__ unsigned fp_kind(unsigned k) { return k < 30u ? k / 6u : (k == 30u ? 2u : k == 31u ? 3u : k == 32u ? 0u : 4u); }
__device__ uint32_t fp_first(unsigned cluster, unsigned rank, unsigned t, unsigned k) {
  return fp_value(fp_kind(k), t + k + 3u * rank + 11u * cluster);
}
__device__ uint32_t fp_arg(unsigned cluster, unsigned rank, unsigned t, unsigned k) {
  return fp_value(fp_kind(k), t * 5u + 3u * k + 7u + rank + 17u * cluster);
}
// The byte of FP slot k in a thread's 160: 16-bit ones sit in the low or the high half of their word.
__device__ unsigned fp_byte(unsigned t, unsigned k) {
  const unsigned kind = fp_kind(k);
  return kFp + kFpSlot * t + 4u * k + ((kind == 0u || kind == 1u) ? 2u * ((t + k) & 1u) : 0u);
}

__device__ uint32_t own(unsigned byte) { return uint32_t(__cvta_generic_to_shared(reinterpret_cast<uint8_t*>(smem) + byte)); }

__device__ uint32_t mapa(uint32_t address, uint32_t rank) {
#ifdef __CUDACC__
  uint32_t out;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(address), "r"(rank));
  return out;
#else
  namespace p = ::emu::ptx;
  return uint32_t(p::address<p::Query::map, p::Space::cluster, false>("mapa.shared::cluster.u32", address, rank));
#endif
}

#ifdef __CUDACC__
#define LD(SEM, SC, TY, R, v, a) asm volatile("ld." #SEM "." #SC ".shared::cluster." TY " %0, [%1];" : "=" R(v) : "r"(a) : "memory")
#define ST(SEM, SC, TY, R, a, v) asm volatile("st." #SEM "." #SC ".shared::cluster." TY " [%0], %1;" ::"r"(a), R(v) : "memory")
#define LDV2(SEM, SC, TY, R, v, a) \
  asm volatile("ld." #SEM "." #SC ".shared::cluster.v2." TY " {%0, %1}, [%2];" : "=" R(v[0]), "=" R(v[1]) : "r"(a) : "memory")
#define LDV4(SEM, SC, TY, R, v, a)                                                                                 \
  asm volatile("ld." #SEM "." #SC ".shared::cluster.v4." TY " {%0, %1, %2, %3}, [%4];"                             \
               : "=" R(v[0]), "=" R(v[1]), "=" R(v[2]), "=" R(v[3]) : "r"(a) : "memory")
#define LDV8(SEM, SC, TY, R, v, a)                                                                                  \
  asm volatile("ld." #SEM "." #SC ".shared::cluster.v8." TY " {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"              \
               : "=" R(v[0]), "=" R(v[1]), "=" R(v[2]), "=" R(v[3]), "=" R(v[4]), "=" R(v[5]), "=" R(v[6]), "=" R(v[7]) \
               : "r"(a) : "memory")
#define STV8(SEM, SC, TY, R, a, v)                                                                               \
  asm volatile("st." #SEM "." #SC ".shared::cluster.v8." TY " [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"r"(a), \
               R(v[0]), R(v[1]), R(v[2]), R(v[3]), R(v[4]), R(v[5]), R(v[6]), R(v[7]) : "memory")
#define STV2(SEM, SC, TY, R, a, v) \
  asm volatile("st." #SEM "." #SC ".shared::cluster.v2." TY " [%0], {%1, %2};" ::"r"(a), R(v[0]), R(v[1]) : "memory")
#define STV4(SEM, SC, TY, R, a, v)                                                                                    \
  asm volatile("st." #SEM "." #SC ".shared::cluster.v4." TY " [%0], {%1, %2, %3, %4};" ::"r"(a), R(v[0]), R(v[1]), \
               R(v[2]), R(v[3]) : "memory")
#define LD128(SEM, SC, lo, hi, a)                                                                                     \
  asm volatile("{ .reg .b128 q; ld." #SEM "." #SC ".shared::cluster.b128 q, [%2]; mov.b128 {%0, %1}, q; }"           \
               : "=l"(lo), "=l"(hi) : "r"(a) : "memory")
#define ST128(SEM, SC, a, lo, hi)                                                                                     \
  asm volatile("{ .reg .b128 q; mov.b128 q, {%1, %2}; st." #SEM "." #SC ".shared::cluster.b128 [%0], q; }" ::"r"(a), \
               "l"(lo), "l"(hi) : "memory")
// atom and red .add on numbers: PRE is "atom", "atom.acquire.gpu" and so on; F, S and C are the engine's.
#define ATOM16(PRE, TY, F, S, C, old, a, b)                                                                 \
  do {                                                                                                      \
    uint16_t o16;                                                                                           \
    asm volatile(PRE ".shared::cluster.add." TY " %0, [%1], %2;" : "=h"(o16) : "r"(a), "h"(uint16_t(b)) : "memory"); \
    old = o16;                                                                                              \
  } while (0)
#define ATOM32(PRE, TY, F, S, C, old, a, b) \
  asm volatile(PRE ".shared::cluster.add." TY " %0, [%1], %2;" : "=r"(old) : "r"(a), "r"(b) : "memory")
#define RED16(PRE, TY, F, S, C, a, b) \
  asm volatile(PRE ".shared::cluster.add." TY " [%0], %1;" ::"r"(a), "h"(uint16_t(b)) : "memory")
#define RED32(PRE, TY, F, S, C, a, b) asm volatile(PRE ".shared::cluster.add." TY " [%0], %1;" ::"r"(a), "r"(b) : "memory")
#else
namespace d = ::emu::ptx::dsmem;
#define EMU_SEM_relaxed d::Sem::Relaxed
#define EMU_SEM_acquire d::Sem::Acquire
#define EMU_SEM_release d::Sem::Release
#define EMU_SC_cta d::Scope::Cta
#define EMU_SC_cluster d::Scope::Cluster
#define EMU_SC_gpu d::Scope::Gpu
#define EMU_SC_sys d::Scope::Sys
template <class T, d::Sem S, d::Scope C>
T load1(uint64_t a) {
  T v;
  d::load<T, 1, S, C>(a, &v);
  return v;
}
template <class T, d::Sem S, d::Scope C>
void store1(uint64_t a, T v) {
  d::store<T, 1, S, C>(a, &v);
}
// TY is a type of the engine: uint8_t and so on. A signed one is loaded as its unsigned twin, and extended.
template <class T> struct Raw { using type = std::make_unsigned_t<T>; };
#define LD(SEM, SC, TY, R, v, a) \
  v = std::remove_reference_t<decltype(v)>(TY(load1<Raw<TY>::type, EMU_SEM_##SEM, EMU_SC_##SC>(a)))
#define ST(SEM, SC, TY, R, a, v) store1<Raw<TY>::type, EMU_SEM_##SEM, EMU_SC_##SC>(a, Raw<TY>::type(v))
#define LDVN(N, SEM, SC, TY, v, a)                                              \
  do {                                                                          \
    Raw<TY>::type raw[N];                                                       \
    d::load<Raw<TY>::type, N, EMU_SEM_##SEM, EMU_SC_##SC>(a, raw);              \
    for (unsigned i = 0; i < N; ++i) v[i] = std::remove_reference_t<decltype(v[0])>(TY(raw[i])); \
  } while (0)
#define STVN(N, SEM, SC, TY, a, v)                                              \
  do {                                                                          \
    Raw<TY>::type raw[N];                                                       \
    for (unsigned i = 0; i < N; ++i) raw[i] = Raw<TY>::type(v[i]);              \
    d::store<Raw<TY>::type, N, EMU_SEM_##SEM, EMU_SC_##SC>(a, raw);             \
  } while (0)
#define LDV2(SEM, SC, TY, R, v, a) LDVN(2, SEM, SC, TY, v, a)
#define LDV4(SEM, SC, TY, R, v, a) LDVN(4, SEM, SC, TY, v, a)
#define STV2(SEM, SC, TY, R, a, v) STVN(2, SEM, SC, TY, a, v)
#define LDV8(SEM, SC, TY, R, v, a) LDVN(8, SEM, SC, TY, v, a)
#define STV8(SEM, SC, TY, R, a, v) STVN(8, SEM, SC, TY, a, v)
#define STV4(SEM, SC, TY, R, a, v) STVN(4, SEM, SC, TY, a, v)
#define LD128(SEM, SC, lo, hi, a)                                                              \
  do {                                                                                         \
    const unsigned __int128 q = load1<unsigned __int128, EMU_SEM_##SEM, EMU_SC_##SC>(a);       \
    lo = uint64_t(q), hi = uint64_t(q >> 64);                                                  \
  } while (0)
#define ST128(SEM, SC, a, lo, hi) \
  store1<unsigned __int128, EMU_SEM_##SEM, EMU_SC_##SC>(a, (unsigned __int128)(hi) << 64 | (lo))
#define ATOM16(PRE, TY, F, S, C, old, a, b) old = d::add<d::Fp::F, d::Sem::S, d::Scope::C>(a, b)
#define ATOM32(PRE, TY, F, S, C, old, a, b) old = d::add<d::Fp::F, d::Sem::S, d::Scope::C>(a, b)
#define RED16(PRE, TY, F, S, C, a, b) (void)d::add<d::Fp::F, d::Sem::S, d::Scope::C>(a, b)
#define RED32(PRE, TY, F, S, C, a, b) (void)d::add<d::Fp::F, d::Sem::S, d::Scope::C>(a, b)
#endif

#ifdef __CUDACC__
// The PTX types, with their registers.
#define U8 "u8", "r"
#define S8 "s8", "r"
#define B16 "b16", "r"
#define S16 "s16", "r"
#define U32 "u32", "r"
#define U64 "u64", "l"
#define F64R "f64", "l"
#define F32R "f32", "r"
#define U16H "u16", "h"
#define S16H "s16", "h"
#define U8H "u8", "h"
#define B16H "b16", "h"
#define S8H "s8", "h"
#define B64 "b64", "l"
#else
#define U8 uint8_t, _
#define S8 int8_t, _
#define B16 uint16_t, _
#define S16 int16_t, _
#define U32 uint32_t, _
#define U64 uint64_t, _
#define F64R uint64_t, _
#define F32R uint32_t, _
#define U16H uint16_t, _
#define S16H int16_t, _
#define U8H uint8_t, _
#define B16H uint16_t, _
#define S8H int8_t, _
#define B64 uint64_t, _
#endif
#define X(M, ...) M(__VA_ARGS__)  // so that a type above counts as its two arguments

KERNEL void dsmem_kernel(uint32_t* out, bool wrong_rank, bool wrong_order, bool remote_pair, unsigned v8) {
  const unsigned t = threadIdx.x;
  const unsigned rank = __clusterRelativeBlockRank();
  const unsigned cluster = blockIdx.x / kRanks;
  for (unsigned w = t; w < kWords; w += kThreads) smem[w] = init_word(cluster, rank, w);
  __syncthreads();
  for (unsigned k = 0; k < kFpOps; ++k) {  // each thread's FP slots: the word, or the half of it, that it aims at
    const unsigned byte = fp_byte(t, k), kind = fp_kind(k);
    const uint32_t v = fp_first(cluster, rank, t, k);
    if (kind == 0u || kind == 1u) reinterpret_cast<uint16_t*>(smem)[byte / 2u] = uint16_t(v);
    else smem[byte / 4u] = v;
  }
  smem[(kMail + 32u * t + 16u) / 4u] = 0u;  // the flag of this thread's mailbox
  smem[(kFp + kFpSlot * t + 136u) / 4u] = 0x3C003C00u;  // the pairs of --remote-pair: (1, 1) in FP16
  smem[(kFp + kFpSlot * t + 140u) / 4u] = 0x3F803F80u;  // and in BF16
  if (t == 0) {
    smem[kRed / 4 + 0] = 0x00000000u;  // f16 in the low half, bf16 in the high half
    smem[kRed / 4 + 1] = 0x80000000u;  // f16x2: (-0, +0)
    smem[kRed / 4 + 2] = 0x3F800000u;  // bf16x2: (1, 0)
    smem[kRed / 4 + 3] = 0x80000000u;  // f32 red: -0
    smem[kRed / 4 + 4] = 0x40000000u;  // f32 atom: 2
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t rec[kRecord] = {};
  // Loads from rank r+1 (the control: r+3).
  const uint32_t L = mapa(own(0), (rank + (wrong_rank ? 3u : 1u)) % kRanks);
  X(LD, relaxed, cta, U32, rec[0], L + 4u * t);
  X(LD, relaxed, cluster, U32, rec[1], L + 4u * (t + 32u));
  X(LD, relaxed, gpu, U32, rec[2], L + 4u * (t + 64u));
  X(LD, relaxed, sys, U32, rec[3], L + 4u * (t + 96u));
  X(LD, acquire, cta, U32, rec[4], L + 4u * (t + 128u));
  X(LD, acquire, cluster, U32, rec[5], L + 4u * (t + 160u));
  X(LD, acquire, gpu, U32, rec[6], L + 4u * (t + 192u));
  X(LD, acquire, sys, U32, rec[7], L + 4u * (t + 224u));
  X(LD, acquire, cluster, S8, rec[8], L + 1024u + 3u * t);
  X(LD, relaxed, gpu, U8, rec[9], L + 1024u + 3u * t + 1u);
  X(LD, acquire, sys, S16, rec[10], L + 1152u + 2u * t);
  X(LD, relaxed, cta, B16, rec[11], L + 1216u + 2u * t);
  uint64_t v64 = 0, w64 = 0;
  X(LD, acquire, cluster, U64, v64, L + 1280u + 8u * t);
  rec[12] = uint32_t(v64), rec[13] = uint32_t(v64 >> 32);
  X(LD, relaxed, sys, F64R, v64, L + 1536u + 8u * ((t + 7u) % 32u));
  rec[14] = uint32_t(v64), rec[15] = uint32_t(v64 >> 32);
  X(LD, relaxed, cluster, F32R, rec[16], L + 1792u + 4u * t);
  LD128(acquire, cluster, v64, w64, L + 16u * t);
  rec[17] = uint32_t(v64), rec[18] = uint32_t(v64 >> 32), rec[19] = uint32_t(w64), rec[20] = uint32_t(w64 >> 32);
  X(LDV2, relaxed, gpu, U32, (rec + 21), L + 512u + 8u * t);
  X(LDV4, acquire, cta, U32, (rec + 23), L + 768u + 16u * ((t + 9u) % 32u));
  {
    uint64_t q[2];
    X(LDV2, acquire, sys, U64, q, L + 1280u + 16u * ((t + 3u) % 32u));
    rec[27] = uint32_t(q[0]), rec[28] = uint32_t(q[0] >> 32), rec[29] = uint32_t(q[1]), rec[30] = uint32_t(q[1] >> 32);
  }
  {
    uint16_t h[8];
    X(LDV4, relaxed, cluster, U16H, h, L + 8u * ((t + 13u) % 32u));
    rec[31] = uint32_t(h[1]) << 16 | h[0], rec[32] = uint32_t(h[3]) << 16 | h[2];
    X(LDV4, acquire, gpu, U8H, h, L + 256u + 4u * t);
    rec[33] = uint32_t(h[3]) << 24 | uint32_t(h[2]) << 16 | uint32_t(h[1]) << 8 | h[0];
    X(LDV2, relaxed, cta, U8H, h, L + 384u + 2u * t);
    rec[34] = uint32_t(h[1]) << 16 | h[0];
    X(LDV2, acquire, sys, S8H, h, L + 448u + 2u * t);
    rec[35] = uint32_t(h[1]) << 16 | h[0];
    X(LDV2, acquire, cluster, S16H, h, L + 640u + 4u * t);
    rec[36] = uint32_t(h[1]) << 16 | h[0];
    if (v8 == 1) {  // in place of the v2.u8 load: what a GB10 gives for ld.v8, which the emulator refuses
      X(LDV8, relaxed, cta, U8H, h, L + 384u + 8u * (t % 8u));
      rec[34] = uint32_t(h[3]) << 24 | uint32_t(h[2]) << 16 | uint32_t(h[1]) << 8 | h[0];
      rec[35] = uint32_t(h[7]) << 24 | uint32_t(h[6]) << 16 | uint32_t(h[5]) << 8 | h[4];
    }
  }

  // Stores to rank r+2, 128 bytes for each thread.
  const uint32_t S = mapa(own(0), (rank + 2u) % kRanks) + kStore + 128u * t;
  X(ST, relaxed, cta, U32, S + 0u, arg32(rank, t, 0u));
  X(ST, relaxed, cluster, U32, S + 4u, arg32(rank, t, 1u));
  X(ST, relaxed, gpu, U32, S + 8u, arg32(rank, t, 2u));
  X(ST, relaxed, sys, U32, S + 12u, arg32(rank, t, 3u));
  X(ST, release, cta, U32, S + 16u, arg32(rank, t, 4u));
  X(ST, release, cluster, U32, S + 20u, arg32(rank, t, 5u));
  X(ST, release, gpu, U32, S + 24u, arg32(rank, t, 6u));
  X(ST, release, sys, U32, S + 28u, arg32(rank, t, 7u));
  X(ST, release, cluster, U8, S + 32u, arg32(rank, t, 8u) & 0xFFu);
  X(ST, relaxed, cluster, S8, S + 33u, arg32(rank, t, 9u) & 0xFFu);
  X(ST, relaxed, sys, B16H, S + 34u, uint16_t(arg32(rank, t, 10u)));
  {
    const uint16_t b4[4] = {uint16_t(arg32(rank, t, 11u) & 0xFFu), uint16_t(t), uint16_t(rank), uint16_t(0xA5u)};
    X(STV4, relaxed, gpu, U8H, S + 36u, b4);
  }
  X(ST, release, gpu, B64, S + 40u, arg64(rank, t, 12u));
  ST128(relaxed, cta, S + 48u, arg64(rank, t, 13u), arg64(rank, t, 14u));
  {
    const uint32_t v2[2] = {arg32(rank, t, 15u), arg32(rank, t, 16u)};
    X(STV2, release, sys, U32, S + 64u, v2);
    const uint16_t h4[4] = {uint16_t(arg32(rank, t, 17u)), uint16_t(arg32(rank, t, 18u)), uint16_t(arg32(rank, t, 19u)),
                            uint16_t(arg32(rank, t, 20u))};
    X(STV4, relaxed, cluster, U16H, S + 72u, h4);
    const uint32_t v4[4] = {arg32(rank, t, 21u), arg32(rank, t, 22u), arg32(rank, t, 23u), arg32(rank, t, 24u)};
    X(STV4, release, cta, U32, S + 80u, v4);
    const uint64_t q2[2] = {arg64(rank, t, 25u), arg64(rank, t, 26u)};
    X(STV2, relaxed, gpu, U64, S + 96u, q2);
    uint16_t h8[8];
    for (unsigned i = 0; i < 8; ++i) h8[i] = uint16_t(arg32(rank, t, 27u + i));
    X(STV4, release, cluster, B16H, S + 112u, h8);
    X(STV2, relaxed, sys, B16H, S + 120u, (h8 + 4));
    X(STV2, release, gpu, U8H, S + 124u, (h8 + 6));
    if (v8 == 2) {  // the same for st.v8, of other numbers over the 16 bytes that these 3 stored
      for (unsigned i = 0; i < 8; ++i) h8[i] = uint16_t(~h8[i]);
      X(STV8, release, cluster, B16H, S + 112u, h8);
    }
  }

  // FP atom with an old value on rank r+3, and red, on slots of this thread; then 4 on its own block.
  const uint32_t A = mapa(own(0), (rank + 3u) % kRanks);
  const unsigned aimed = (rank + 3u) % kRanks;  // the slots there are the ones of the thread of the same number
  uint32_t* const o = rec + kLoads + kMailWords;
#define FP_ARGS(k) A + fp_byte(t, k), fp_arg(cluster, aimed, t, k)
  // The pairs on the block's own shared memory, by mapa to its own rank and by cvta in turn: on another block a GB10
  // adds their two words as integers (--remote-pair).
  const uint32_t M = mapa(own(0), rank);
#define PAIR_ARGS(k) ((k) & 1u ? own(0) : M) + fp_byte(t, k), fp_arg(cluster, rank, t, k)
  X(ATOM16, "atom", "noftz.f16", F16, Relaxed, Gpu, o[0], FP_ARGS(0));
  X(ATOM16, "atom.relaxed.cluster", "noftz.f16", F16, Relaxed, Cluster, o[1], FP_ARGS(1));
  X(ATOM16, "atom.acquire.gpu", "noftz.f16", F16, Acquire, Gpu, o[2], FP_ARGS(2));
  X(ATOM16, "atom.acq_rel.sys", "noftz.f16", F16, AcqRel, Sys, o[3], FP_ARGS(3));
  X(RED16, "red.release.cta", "noftz.f16", F16, Release, Cta, FP_ARGS(4));
  X(RED16, "red.cluster", "noftz.f16", F16, Relaxed, Cluster, FP_ARGS(5));
  X(ATOM16, "atom", "noftz.bf16", BF16, Relaxed, Gpu, o[6], FP_ARGS(6));
  X(ATOM16, "atom.relaxed.cta", "noftz.bf16", BF16, Relaxed, Cta, o[7], FP_ARGS(7));
  X(ATOM16, "atom.acquire.cluster", "noftz.bf16", BF16, Acquire, Cluster, o[8], FP_ARGS(8));
  X(ATOM16, "atom.release.gpu", "noftz.bf16", BF16, Release, Gpu, o[9], FP_ARGS(9));
  X(RED16, "red.relaxed.sys", "noftz.bf16", BF16, Relaxed, Sys, FP_ARGS(10));
  X(RED16, "red", "noftz.bf16", BF16, Relaxed, Gpu, FP_ARGS(11));
  X(ATOM32, "atom", "noftz.f16x2", F16x2, Relaxed, Gpu, o[12], PAIR_ARGS(12));
  X(ATOM32, "atom.cluster", "noftz.f16x2", F16x2, Relaxed, Cluster, o[13], PAIR_ARGS(13));
  X(ATOM32, "atom.acquire.sys", "noftz.f16x2", F16x2, Acquire, Sys, o[14], PAIR_ARGS(14));
  X(ATOM32, "atom.acq_rel.cta", "noftz.f16x2", F16x2, AcqRel, Cta, o[15], PAIR_ARGS(15));
  X(RED32, "red.release.cluster", "noftz.f16x2", F16x2, Release, Cluster, PAIR_ARGS(16));
  X(RED32, "red", "noftz.f16x2", F16x2, Relaxed, Gpu, PAIR_ARGS(17));
  X(ATOM32, "atom", "noftz.bf16x2", BF16x2, Relaxed, Gpu, o[18], PAIR_ARGS(18));
  X(ATOM32, "atom.relaxed.gpu", "noftz.bf16x2", BF16x2, Relaxed, Gpu, o[19], PAIR_ARGS(19));
  X(ATOM32, "atom.acquire.cta", "noftz.bf16x2", BF16x2, Acquire, Cta, o[20], PAIR_ARGS(20));
  X(ATOM32, "atom.acq_rel.cluster", "noftz.bf16x2", BF16x2, AcqRel, Cluster, o[21], PAIR_ARGS(21));
  X(RED32, "red.release.sys", "noftz.bf16x2", BF16x2, Release, Sys, PAIR_ARGS(22));
  X(RED32, "red.cta", "noftz.bf16x2", BF16x2, Relaxed, Cta, PAIR_ARGS(23));
  X(ATOM32, "atom", "f32", F32, Relaxed, Gpu, o[24], FP_ARGS(24));
  X(ATOM32, "atom.relaxed.sys", "f32", F32, Relaxed, Sys, o[25], FP_ARGS(25));
  X(ATOM32, "atom.acquire.cluster", "f32", F32, Acquire, Cluster, o[26], FP_ARGS(26));
  X(ATOM32, "atom.release.cta", "f32", F32, Release, Cta, o[27], FP_ARGS(27));
  X(RED32, "red.relaxed.cluster", "f32", F32, Relaxed, Cluster, FP_ARGS(28));
  X(RED32, "red.gpu", "f32", F32, Relaxed, Gpu, FP_ARGS(29));
#undef FP_ARGS
#undef PAIR_ARGS
  if (remote_pair) {  // a pair on rank r+1, which the emulator refuses
    X(RED32, "red", "noftz.f16x2", F16x2, Relaxed, Gpu, mapa(own(0), (rank + 1u) % kRanks) + kFp + kFpSlot * t + 136u, 0x3C003C00u);
    X(RED32, "red", "noftz.bf16x2", BF16x2, Relaxed, Gpu, mapa(own(0), (rank + 1u) % kRanks) + kFp + kFpSlot * t + 140u, 0x3F803F80u);
  }
  // The block's own shared memory: by mapa to its own rank, and by the shared::cta address of cvta.
#define OWN_ARGS(base, k) (base) + fp_byte(t, k), fp_arg(cluster, rank, t, k)
  X(ATOM32, "atom.cluster", "noftz.f16x2", F16x2, Relaxed, Cluster, o[30], OWN_ARGS(M, 30u));
  X(ATOM32, "atom", "noftz.bf16x2", BF16x2, Relaxed, Gpu, o[31], OWN_ARGS(own(0), 31u));
  X(ATOM16, "atom.acq_rel.gpu", "noftz.f16", F16, AcqRel, Gpu, o[32], OWN_ARGS(M, 32u));
  X(ATOM32, "atom.sys", "f32", F32, Relaxed, Sys, o[33], OWN_ARGS(own(0), 33u));
#undef OWN_ARGS

  // Every thread of the cluster on rank 0's counters, with sums that are exact in any order.
  const uint32_t R = mapa(own(0), 0u) + kRed;
  RED16("red.relaxed.cluster", "noftz.f16", F16, Relaxed, Cluster, R + 0u, 0x3C00u);  // 1
  RED16("red", "noftz.bf16", BF16, Relaxed, Gpu, R + 2u, 0x3F80u);                     // 1
  // the pairs by the 32 threads of each block on its own counters
  RED32("red.release.gpu", "noftz.f16x2", F16x2, Release, Gpu, M + kRed + 4u, 0x38003C00u);  // (0.5, 1)
  RED32("red.cluster", "noftz.bf16x2", BF16x2, Relaxed, Cluster, M + kRed + 8u, 0xBF804000u);  // (-1, 2)
  RED32("red.sys", "f32", F32, Relaxed, Sys, R + 12u, 0x3FC00000u);                     // 1.5
  {
    uint32_t ignored;  // the old value depends on the order of the threads
    ATOM32("atom.acq_rel.cluster", "f32", F32, AcqRel, Cluster, ignored, R + 16u, 0x3E800000u);  // 0.25
    (void)ignored;  // nvcc: set but not used
  }

  // A message to the thread of the same number in rank r+1, which waits for it. --wrong-order loads the payload
  // before the barrier after which the producer stores it, so it finds what was there first.
  uint32_t* const mail = rec + kLoads;
  const uint32_t box = mapa(own(0), rank) + kMail + 32u * t;  // this thread's mailbox, where rank r-1 writes
  if (wrong_order) X(LDV4, relaxed, cluster, U32, (mail + 1), box);
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  {
    const uint32_t to = mapa(own(0), (rank + 1u) % kRanks) + kMail + 32u * t;
    const uint32_t payload[4] = {arg32(rank, t, 40u), arg32(rank, t, 41u), arg32(rank, t, 42u), arg32(rank, t, 43u)};
    X(STV4, relaxed, cluster, U32, to, payload);
    X(ST, release, cluster, U32, to + 16u, 0x600D0000u | (rank << 8) | t);
  }
  uint32_t flag = 0;
  for (unsigned spins = 0; flag < 0x600D0000u && spins < (1u << 24); ++spins) X(LD, acquire, cluster, U32, flag, box + 16u);
  mail[0] = flag;
  if (!wrong_order) X(LDV4, relaxed, cluster, U32, (mail + 1), box);

  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  uint32_t* const mine = out + blockIdx.x * kOut;
  for (unsigned w = t; w < kWords; w += kThreads) mine[w] = smem[w];
  for (unsigned i = 0; i < kRecord; ++i) mine[kWords + t * kRecord + i] = rec[i];
}

void require(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "ERROR %s\n", what);
    std::exit(2);
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool wrong_rank = false, wrong_order = false, remote_pair = false;
  unsigned v8 = 0;
  for (int i = 1; i < argc; ++i) {
    if (!wrong_rank && std::strcmp(argv[i], "--wrong-rank") == 0) wrong_rank = true;
    else if (!wrong_order && std::strcmp(argv[i], "--wrong-order") == 0) wrong_order = true;
    else if (!remote_pair && std::strcmp(argv[i], "--remote-pair") == 0) remote_pair = true;
    else if (!v8 && std::strcmp(argv[i], "--v8-load") == 0) v8 = 1;
    else if (!v8 && std::strcmp(argv[i], "--v8-store") == 0) v8 = 2;
    else return 2;
  }
  std::vector<uint32_t> out(size_t(kBlocks) * kOut, 0u);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = kRanks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(kBlocks), dim3(kThreads), kWords * 4, nullptr, &attr, 1};
#ifdef __CUDACC__
  cudaDeviceProp device{};
  require(cudaGetDeviceProperties(&device, 0) == cudaSuccess && device.major == 12 && device.minor == 1 &&
              std::strstr(device.name, "GB10"),
          "expected NVIDIA GB10");
  std::fprintf(stderr, "DEVICE %s cc=%d.%d\n", device.name, device.major, device.minor);
  uint32_t* dev = nullptr;
  require(cudaMalloc(&dev, out.size() * 4) == cudaSuccess, "allocate");
  require(cudaMemset(dev, 0, out.size() * 4) == cudaSuccess, "clear");
  require(cudaLaunchKernelEx(&cfg, dsmem_kernel, dev, wrong_rank, wrong_order, remote_pair, v8) == cudaSuccess, "launch");
  require(cudaDeviceSynchronize() == cudaSuccess, "synchronize");
  require(cudaMemcpy(out.data(), dev, out.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "read");
  cudaFree(dev);
#else
  emu::blocks_together(kRanks, region);
  require(cudaLaunchKernelEx(&cfg, dsmem_kernel, out.data(), wrong_rank, wrong_order, remote_pair, v8) == cudaSuccess, "launch");
#endif
  for (unsigned b = 0; b < kBlocks; ++b) {
    const uint32_t* const blk = out.data() + size_t(b) * kOut;
    for (unsigned t = 0; t < kThreads; ++t) {
      std::printf("THREAD %u %u", b, t);
      for (unsigned i = 0; i < kRecord; ++i) std::printf(" %08x", blk[kWords + t * kRecord + i]);
      std::putchar('\n');
    }
    for (unsigned w = 0; w < kWords; w += 16) {
      std::printf("SMEM %u %04x", b, w * 4);
      for (unsigned i = 0; i < 16 && w + i < kWords; ++i) std::printf(" %08x", blk[w + i]);
      std::putchar('\n');
    }
  }
  std::printf("dsmem_ptx_ordered_fp: %u blocks, %u ordered loads, %u ordered stores, %u FP atom/red, %u messages per block\n",
              kBlocks, 30u * kThreads, 20u * kThreads, 40u * kThreads, kThreads);
  return 0;
}
