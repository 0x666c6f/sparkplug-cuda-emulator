// SPDX-License-Identifier: Apache-2.0
// __hfma, __hfma_sat, __hfma_relu, __hfma2, __hfma2_sat, __hfma2_relu and __hcmadd of __half and __nv_bfloat16 on every (a, b) with 16 fixed
// third operands C[k]: the same source for nvcc and for the emulator. README.md says what is held.
//   allpairs half|bf16 ROWS OUT   ROWS: first operands a, one per line (or "all"); OUT: the rows (uint32), then for result r and row i the
//                                 row digest: the SHA-256 of the row's 16 cell digests (k = 0 .. 15), each cell digest the SHA-256 of its
//                                 results for b = 0 .. 65535.
// Results: scalars get (a, b, C[k]); x2 forms and __hcmadd get A = (P(a), a), B = (Q(b), b), C = (C[15-k], C[k]) as (low, high), and their
// stream has both 16-bit lanes of each word, low first. The cell, the row digest and everything above them are those of the GB10 capture
// (gpuq gate jobs 3317, 3335, 3358, 3384, 3400, 3420, 3458, 3496, 3520); only how the rows are chosen differs.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#ifdef __CUDACC__
#define API __device__
#else
#define API
#endif
constexpr int kResults = 7, kC = 16, kB = 65536;
API constexpr uint32_t P(uint32_t a) { return (a * 40503u + 17u) & 65535u; }
API constexpr uint32_t Q(uint32_t b) { return (b * 109u + 12345u) & 65535u; }
// +0 -0 +inf -inf qNaN -sNaN(payload) +1 -1 +minsub -minsub +max -max +minnorm -minnorm 1-ulp 0.5
#define C_HALF {0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0xFD55, 0x3C00, 0xBC00, 0x0001, 0x8001, 0x7BFF, 0xFBFF, 0x0400, 0x8400, 0x3BFF, 0x3800}
#define C_BF16 {0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFF95, 0x3F80, 0xBF80, 0x0001, 0x8001, 0x7F7F, 0xFF7F, 0x0080, 0x8080, 0x3F7F, 0x3F00}

struct Sha {
  uint32_t h[8];
  unsigned char buf[64];
  uint32_t used;
  uint64_t bytes;
  __host__ __device__ void start() {
    const uint32_t s[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    for (int i = 0; i < 8; ++i) h[i] = s[i];
    used = 0; bytes = 0;
  }
  __host__ __device__ static uint32_t rot(uint32_t x, int r) { return (x >> r) | (x << (32 - r)); }
  __host__ __device__ void block() {
    const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = uint32_t(buf[4 * i]) << 24 | uint32_t(buf[4 * i + 1]) << 16 | uint32_t(buf[4 * i + 2]) << 8 | buf[4 * i + 3];
    for (int i = 16; i < 64; ++i)
      w[i] = w[i - 16] + (rot(w[i - 15], 7) ^ rot(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7] + (rot(w[i - 2], 17) ^ rot(w[i - 2], 19) ^ (w[i - 2] >> 10));
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t t1 = hh + (rot(e, 6) ^ rot(e, 11) ^ rot(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
      const uint32_t t2 = (rot(a, 2) ^ rot(a, 13) ^ rot(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  __host__ __device__ void put(uint16_t v) {
    buf[used++] = (unsigned char)v; buf[used++] = (unsigned char)(v >> 8); bytes += 2;
    if (used == 64) { block(); used = 0; }
  }
  __host__ __device__ void finish(unsigned char* digest) {
    const uint64_t bits = bytes * 8;
    buf[used++] = 0x80;
    if (used > 56) { while (used < 64) buf[used++] = 0; block(); used = 0; }
    while (used < 56) buf[used++] = 0;
    for (int j = 7; j >= 0; --j) buf[used++] = (unsigned char)(bits >> (8 * j));
    block();
    for (int j = 0; j < 8; ++j)
      for (int q = 0; q < 4; ++q) digest[4 * j + q] = (unsigned char)(h[j] >> (24 - 8 * q));
  }
};


template <class T> struct Ty;
template <> struct Ty<__half> {
  using T2 = __half2;
  API static __half of(uint32_t w) { return __ushort_as_half((unsigned short)w); }
  API static uint16_t w(__half x) { return __half_as_ushort(x); }
  API static T2 pair(uint32_t lo, uint32_t hi) { return __halves2half2(of(lo), of(hi)); }
  API static uint32_t w2(T2 v) { return w(__low2half(v)) | uint32_t(w(__high2half(v))) << 16; }
  API static uint16_t c(int k) { constexpr uint16_t t[kC] = C_HALF; return t[k]; }
};
template <> struct Ty<__nv_bfloat16> {
  using T2 = __nv_bfloat162;
  API static __nv_bfloat16 of(uint32_t w) { return __ushort_as_bfloat16((unsigned short)w); }
  API static uint16_t w(__nv_bfloat16 x) { return __bfloat16_as_ushort(x); }
  API static T2 pair(uint32_t lo, uint32_t hi) { return __halves2bfloat162(of(lo), of(hi)); }
  API static uint32_t w2(T2 v) { return w(__low2bfloat16(v)) | uint32_t(w(__high2bfloat16(v))) << 16; }
  API static uint16_t c(int k) { constexpr uint16_t t[kC] = C_BF16; return t[k]; }
};

#ifdef FAULT_SPLIT  // each fma as a rounded product, then a rounded sum (emulator control only)
#define FMA1(p, q, r) __hadd(__hmul(p, q), r)
#define FMA2(p, q, r) __hadd2(__hmul2(p, q), r)
#else
#define FMA1(p, q, r) __hfma(p, q, r)
#define FMA2(p, q, r) __hfma2(p, q, r)
#endif

// o[0..2] scalar words; o[3..8] x2 results as (low, high) words; __hcmadd is written by the caller's Sha as two words from o[9], o[10].
template <class T>
API inline void answers(uint32_t a, uint32_t b, int k, uint16_t* o) {
  using U = Ty<T>;
  using T2 = typename U::T2;
  const T x = U::of(a), y = U::of(b), z = U::of(U::c(k));
#ifdef FAULT_LANES  // the lanes of A, B and C exchanged
  const T2 A = U::pair(a, P(a)), B = U::pair(b, Q(b)), C = U::pair(U::c(k), U::c(15 - k));
#else
  const T2 A = U::pair(P(a), a), B = U::pair(Q(b), b), C = U::pair(U::c(15 - k), U::c(k));
#endif
  o[0] = U::w(FMA1(x, y, z));
#if defined(FAULT_SAT)  // _sat without the clamp
  o[1] = U::w(FMA1(x, y, z));
  const uint32_t s = U::w2(FMA2(A, B, C));
#elif defined(FAULT_SPLIT)
  o[1] = U::w(__hadd_sat(__hmul(x, y), z));
  const uint32_t s = U::w2(__hadd2_sat(__hmul2(A, B), C));
#else
  o[1] = U::w(__hfma_sat(x, y, z));
  const uint32_t s = U::w2(__hfma2_sat(A, B, C));
#endif
#if defined(FAULT_RELU)  // _relu without ReLU
  o[2] = U::w(FMA1(x, y, z));
  const uint32_t r = U::w2(FMA2(A, B, C));
#elif defined(FAULT_SPLIT)
  o[2] = U::w(__hmax_nan(__hadd(__hmul(x, y), z), U::of(0)));
  const uint32_t r = U::w2(__hmax2_nan(__hadd2(__hmul2(A, B), C), U::pair(0, 0)));
#else
  o[2] = U::w(__hfma_relu(x, y, z));
  const uint32_t r = U::w2(__hfma2_relu(A, B, C));
#endif
  const uint32_t p = U::w2(FMA2(A, B, C));
#ifdef FAULT_SPLIT  // __hcmadd's four steps as the header has them, each split
  const uint32_t wa = U::w2(A), wb = U::w2(B), wc = U::w2(C);
  const T ax = U::of(wa & 0xFFFF), ay = U::of(wa >> 16), bx = U::of(wb & 0xFFFF), by = U::of(wb >> 16);
  T re = FMA1(ax, bx, U::of(wc & 0xFFFF)), im = FMA1(ax, by, U::of(wc >> 16));
  re = FMA1(__hneg(ay), by, re);
  im = FMA1(ay, bx, im);
  const uint32_t m = U::w(re) | uint32_t(U::w(im)) << 16;
#else
  const uint32_t m = U::w2(__hcmadd(A, B, C));
#endif
  o[3] = p & 0xFFFF; o[4] = p >> 16; o[5] = s & 0xFFFF; o[6] = s >> 16; o[7] = r & 0xFFFF; o[8] = r >> 16; o[9] = m & 0xFFFF; o[10] = m >> 16;
#ifdef FAULT_FLIP  // one bit of every result at a = b = C[6] = 1.0, k = 6
  if (a == U::c(6) && b == U::c(6) && k == 6)
    for (int i = 0; i < 11; ++i) o[i] ^= 1;
#endif
}

// Stream element per result: scalars one word, x2 forms and __hcmadd two words (low, high): 7 digests per (row, k), in the order
// __hfma, __hfma_sat, __hfma_relu, __hfma2, __hfma2_sat, __hfma2_relu, __hcmadd.
template <class T>
API inline void cell(uint32_t a, int k, unsigned char* out /* 7 x 32 */, size_t stride) {
  Sha sha[kResults];
  for (auto& s : sha) s.start();
  uint16_t o[11];
  for (uint32_t b = 0; b < uint32_t(kB); ++b) {
    answers<T>(a, b, k, o);
    sha[0].put(o[0]); sha[1].put(o[1]); sha[2].put(o[2]);
    sha[3].put(o[3]); sha[3].put(o[4]); sha[4].put(o[5]); sha[4].put(o[6]); sha[5].put(o[7]); sha[5].put(o[8]);
    sha[6].put(o[9]); sha[6].put(o[10]);
  }
  for (int r = 0; r < kResults; ++r) sha[r].finish(out + r * stride);
}

#ifdef __CUDACC__
template <class T>
__global__ void cells(const uint32_t* list, int n, unsigned char* dig) {
  const int t = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (t >= n * kC) return;
  cell<T>(list[t / kC], t % kC, dig + size_t(t) * 32, size_t(n) * kC * 32);
}
// Row digest from the 16 cell digests of the row, one thread per (result, row).
__global__ void reduce(int n, const unsigned char* cell_dig, unsigned char* row_dig) {
  const int t = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (t >= n * kResults) return;
  const int r = t / n, i = t % n;
  Sha sha;
  sha.start();
  const unsigned char* c = cell_dig + (size_t(r) * n * kC + size_t(i) * kC) * 32;
  for (int j = 0; j < kC * 32; j += 2) sha.put(uint16_t(c[j] | c[j + 1] << 8));
  sha.finish(row_dig + (size_t(r) * n + i) * 32);
}
#endif

template <class T>
static bool run(const std::vector<uint32_t>& list, std::vector<unsigned char>& rows) {
  const int n = int(list.size());
  rows.assign(size_t(kResults) * n * 32, 0);
#ifdef __CUDACC__
  uint32_t* dl; unsigned char *dc, *dr;
  if (cudaMalloc(&dl, n * 4) || cudaMalloc(&dc, size_t(kResults) * n * kC * 32) || cudaMalloc(&dr, rows.size()) ||
      cudaMemcpy(dl, list.data(), n * 4, cudaMemcpyHostToDevice)) return false;
  cells<T><<<(n * kC + 63) / 64, 64>>>(dl, n, dc);
  reduce<<<(n * kResults + 63) / 64, 64>>>(n, dc, dr);
  const bool ok = !cudaMemcpy(rows.data(), dr, rows.size(), cudaMemcpyDeviceToHost) && cudaGetLastError() == cudaSuccess;
  cudaFree(dl); cudaFree(dc); cudaFree(dr);
  return ok;
#else
  std::vector<unsigned char> cd(size_t(kResults) * n * kC * 32);
  const unsigned m = std::thread::hardware_concurrency() ? std::thread::hardware_concurrency() : 4;
  std::vector<std::thread> pool;
  for (unsigned th = 0; th < m; ++th)
    pool.emplace_back([&, th] {
      for (int t = int(th); t < n * kC; t += int(m)) cell<T>(list[t / kC], t % kC, cd.data() + size_t(t) * 32, size_t(n) * kC * 32);
    });
  for (auto& p : pool) p.join();
  for (int r = 0; r < kResults; ++r)
    for (int i = 0; i < n; ++i) {
      Sha sha;
      sha.start();
      const unsigned char* c = cd.data() + (size_t(r) * n * kC + size_t(i) * kC) * 32;
      for (int j = 0; j < kC * 32; j += 2) sha.put(uint16_t(c[j] | c[j + 1] << 8));
      sha.finish(rows.data() + (size_t(r) * n + i) * 32);
    }
  return true;
#endif
}

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const bool half = !std::strcmp(argv[1], "half");
  std::vector<uint32_t> list;
  FILE* in = std::fopen(argv[2], "r");
  if (!in) return 2;
  char line[64];
  while (std::fgets(line, sizeof line, in)) {
    if (!std::strncmp(line, "all", 3)) {
      for (uint32_t a = 0; a < 65536; ++a) list.push_back(a);
    } else if (line[0] != '#' && line[0] != '\n') {
      list.push_back(uint32_t(std::strtoul(line, nullptr, 0)));
    }
  }
  std::fclose(in);
  std::vector<unsigned char> rows;
  if (list.empty() || !(half ? run<__half>(list, rows) : run<__nv_bfloat16>(list, rows))) return 3;
  FILE* out = std::fopen(argv[3], "wb");
  return !out || std::fwrite(list.data(), 4, list.size(), out) != list.size() || std::fwrite(rows.data(), 1, rows.size(), out) != rows.size() ||
         std::fclose(out);
}
