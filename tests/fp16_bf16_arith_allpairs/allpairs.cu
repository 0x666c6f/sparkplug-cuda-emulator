// SPDX-License-Identifier: Apache-2.0
// The two-operand arithmetic of __half and __nv_bfloat16 over every ordered pair of 16-bit words: the same source for nvcc and for the emulator.
//   allpairs TYPE ROWS OUT   TYPE: half or bf16; ROWS: a text file of first words a (one per line, or "all"); OUT: for each of the 26 results of
//                            TYPE (listed below, in order) and each a, the SHA-256 of the 65,536 results for b = 0 .. 65535 as little-endian words.
// Each row is hashed as soon as it is computed; no matrix of all results is kept. The x2 forms get (a, b) in their low lane and (P(a), Q(b)) in
// their high lane, two odd affine permutations modulo 65,536, so each lane sees every ordered pair once.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

constexpr int kResults = 26, kRow = 65536;
__host__ __device__ constexpr uint32_t P(uint32_t a) { return (a * 40503u + 17u) & 65535u; }
__host__ __device__ constexpr uint32_t Q(uint32_t b) { return (b * 109u + 12345u) & 65535u; }

__host__ __device__ inline __half of(uint32_t w, __half) { return __ushort_as_half((unsigned short)w); }
__host__ __device__ inline __nv_bfloat16 of(uint32_t w, __nv_bfloat16) { return __ushort_as_bfloat16((unsigned short)w); }
__host__ __device__ inline uint16_t word(__half x) { return __half_as_ushort(x); }
__host__ __device__ inline uint16_t word(__nv_bfloat16 x) { return __bfloat16_as_ushort(x); }
__host__ __device__ inline __half2 pack(__half l, __half h) { return __halves2half2(l, h); }
__host__ __device__ inline __nv_bfloat162 pack(__nv_bfloat16 l, __nv_bfloat16 h) { return __halves2bfloat162(l, h); }
__host__ __device__ inline void lanes(__half2 v, uint16_t* o) { o[0] = word(__low2half(v)); o[1] = word(__high2half(v)); }
__host__ __device__ inline void lanes(__nv_bfloat162 v, uint16_t* o) { o[0] = word(__low2bfloat16(v)); o[1] = word(__high2bfloat16(v)); }
#ifdef FAULT_RZ  // __hmul rounded toward zero: the product of two 16-bit floats is exact in FP32, so this is the product, truncated
__host__ __device__ inline __half mul_rz(__half x, __half y) { return __float2half_rz(__half2float(x) * __half2float(y)); }
__host__ __device__ inline __nv_bfloat16 mul_rz(__nv_bfloat16 x, __nv_bfloat16 y) { return __float2bfloat16_rz(__bfloat162float(x) * __bfloat162float(y)); }
#define MUL(x, y) mul_rz(x, y)
#else
#define MUL(x, y) __hmul(x, y)
#endif
#ifdef FAULT_NANRULE  // min and max with the NaN rule of the other variant
#define MAX(x, y) __hmax_nan(x, y)
#define MIN(x, y) __hmin_nan(x, y)
#define MAX_NAN(x, y) __hmax(x, y)
#define MIN_NAN(x, y) __hmin(x, y)
#define MAX2(x, y) __hmax2_nan(x, y)
#define MIN2(x, y) __hmin2_nan(x, y)
#define MAX2_NAN(x, y) __hmax2(x, y)
#define MIN2_NAN(x, y) __hmin2(x, y)
#else
#define MAX(x, y) __hmax(x, y)
#define MIN(x, y) __hmin(x, y)
#define MAX_NAN(x, y) __hmax_nan(x, y)
#define MIN_NAN(x, y) __hmin_nan(x, y)
#define MAX2(x, y) __hmax2(x, y)
#define MIN2(x, y) __hmin2(x, y)
#define MAX2_NAN(x, y) __hmax2_nan(x, y)
#define MIN2_NAN(x, y) __hmin2_nan(x, y)
#endif
#ifdef FAULT_SAT  // the _sat forms without their clamp to [0, 1]
#define ADD_SAT(x, y) __hadd_rn(x, y)
#define SUB_SAT(x, y) __hsub_rn(x, y)
#define MUL_SAT(x, y) __hmul_rn(x, y)
#else
#define ADD_SAT(x, y) __hadd_sat(x, y)
#define SUB_SAT(x, y) __hsub_sat(x, y)
#define MUL_SAT(x, y) __hmul_sat(x, y)
#endif

// The results, in order: hadd_rn hadd_sat hsub hsub_rn hsub_sat hmul hmul_rn hmul_sat hmax hmin hmax_nan hmin_nan, then the low and high
// lanes of hadd2 hsub2 hmul2 hmax2 hmin2 hmax2_nan hmin2_nan.

// The 26 results of the pair (a, b) into o[0..25], in that order.
template <class T> __host__ __device__ inline void answers(uint32_t a, uint32_t b, uint16_t* o) {
  const T x = of(a, T()), y = of(b, T());
  o[0] = word(__hadd_rn(x, y)); o[1] = word(ADD_SAT(x, y)); o[2] = word(__hsub(x, y)); o[3] = word(__hsub_rn(x, y)); o[4] = word(SUB_SAT(x, y));
  o[5] = word(MUL(x, y)); o[6] = word(__hmul_rn(x, y)); o[7] = word(MUL_SAT(x, y));
  o[8] = word(MAX(x, y)); o[9] = word(MIN(x, y)); o[10] = word(MAX_NAN(x, y)); o[11] = word(MIN_NAN(x, y));
  const auto x2 = pack(x, of(P(a), T())), y2 = pack(y, of(Q(b), T()));
  lanes(__hadd2(x2, y2), o + 12); lanes(__hsub2(x2, y2), o + 14); lanes(__hmul2(x2, y2), o + 16);
  lanes(MAX2(x2, y2), o + 18); lanes(MIN2(x2, y2), o + 20); lanes(MAX2_NAN(x2, y2), o + 22); lanes(MIN2_NAN(x2, y2), o + 24);
#ifdef FAULT_FLIP  // one result bit changed in each of the 26 results: the pair (0x3C00, 0x4000), whose row is in the CTest subset
  if (a == 0x3C00 && b == 0x4000)
    for (int r = 0; r < kResults; ++r) o[r] ^= 1;
#endif
}

// SHA-256 of n bytes.
static void sha256(const unsigned char* p, size_t n, unsigned char* digest) {
  static const uint32_t k[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
      0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
      0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
      0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  auto rot = [](uint32_t x, int r) { return (x >> r) | (x << (32 - r)); };
  auto block = [&](const unsigned char* c) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = uint32_t(c[4 * i]) << 24 | uint32_t(c[4 * i + 1]) << 16 | uint32_t(c[4 * i + 2]) << 8 | c[4 * i + 3];
    for (int i = 16; i < 64; ++i)
      w[i] = w[i - 16] + (rot(w[i - 15], 7) ^ rot(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7] + (rot(w[i - 2], 17) ^ rot(w[i - 2], 19) ^ (w[i - 2] >> 10));
    uint32_t a = h[0], b = h[1], c2 = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t t1 = hh + (rot(e, 6) ^ rot(e, 11) ^ rot(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
      const uint32_t t2 = (rot(a, 2) ^ rot(a, 13) ^ rot(a, 22)) + ((a & b) ^ (a & c2) ^ (b & c2));
      hh = g; g = f; f = e; e = d + t1; d = c2; c2 = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c2; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  };
  size_t i = 0;
  for (; i + 64 <= n; i += 64) block(p + i);
  unsigned char last[128] = {};
  const size_t rest = n - i;
  std::memcpy(last, p + i, rest);
  last[rest] = 0x80;
  const size_t total = rest + 9 <= 64 ? 64 : 128;
  for (int j = 0; j < 8; ++j) last[total - 1 - j] = (unsigned char)((uint64_t(n) * 8) >> (8 * j));
  for (size_t j = 0; j < total; j += 64) block(last + j);
  for (int j = 0; j < 8; ++j)
    for (int b = 0; b < 4; ++b) digest[4 * j + b] = (unsigned char)(h[j] >> (24 - 8 * b));
}

#ifdef __CUDACC__
template <class T> __global__ void rows_kernel(const uint32_t* list, int count, uint16_t* results) {
  const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= uint64_t(count) * kRow) return;
  const uint32_t row = uint32_t(i / kRow), b = uint32_t(i % kRow);
  uint16_t o[kResults];
  answers<T>(list[row], b, o);
  for (int r = 0; r < kResults; ++r) results[(uint64_t(row) * kResults + r) * kRow + b] = o[r];
}
#endif

#ifndef __CUDACC__
// The digests of all rows of the list into digests[r][row], each row hashed as soon as it is computed.
template <class T> static void rows(const std::vector<uint32_t>& list, std::vector<unsigned char>& digests, unsigned threads) {
  const int n = int(list.size());
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      std::vector<uint16_t> w(size_t(kResults) * kRow);
      std::vector<unsigned char> bytes(kRow * 2);
      uint16_t o[kResults];
      for (int row = int(t); row < n; row += int(threads)) {
        for (uint32_t b = 0; b < uint32_t(kRow); ++b) {
          answers<T>(list[row], b, o);
          for (int r = 0; r < kResults; ++r) w[size_t(r) * kRow + b] = o[r];
        }
        for (int r = 0; r < kResults; ++r) {
          for (int b = 0; b < kRow; ++b) { bytes[2 * b] = (unsigned char)w[size_t(r) * kRow + b]; bytes[2 * b + 1] = (unsigned char)(w[size_t(r) * kRow + b] >> 8); }
          sha256(bytes.data(), bytes.size(), &digests[(size_t(r) * n + row) * 32]);
        }
      }
    });
  for (auto& th : pool) th.join();
}
#endif

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const std::string type = argv[1];
  if (type != "half" && type != "bf16") return 2;
  std::vector<uint32_t> list;
  FILE* in = std::fopen(argv[2], "r");
  if (!in) return 2;
  char line[64];
  while (std::fgets(line, sizeof line, in)) {
    if (std::string(line).rfind("all", 0) == 0) {
      for (uint32_t a = 0; a < kRow; ++a) list.push_back(a);
    } else if (line[0] != '#' && line[0] != '\n') {
      list.push_back(uint32_t(std::strtoul(line, nullptr, 0)));
    }
  }
  std::fclose(in);
  const int n = int(list.size());
  std::vector<unsigned char> digests(size_t(kResults) * n * 32);
  const unsigned threads = std::thread::hardware_concurrency() ? std::thread::hardware_concurrency() : 4;
#ifdef __CUDACC__
  const int chunk = 64;  // rows at a time: 64 rows of 26 results of 65,536 words on the GPU, hashed on the host before the next block
  std::vector<uint16_t> block(size_t(chunk) * kResults * kRow);
  uint32_t* dlist; uint16_t* dres;
  if (cudaMalloc(&dlist, n * 4) || cudaMalloc(&dres, block.size() * 2) || cudaMemcpy(dlist, list.data(), n * 4, cudaMemcpyHostToDevice)) return 3;
  for (int first = 0; first < n; first += chunk) {
    const int count = n - first < chunk ? n - first : chunk;
    const unsigned grid = unsigned((uint64_t(count) * kRow + 255) / 256);
    if (type == "half") rows_kernel<__half><<<grid, 256>>>(dlist + first, count, dres);
    else rows_kernel<__nv_bfloat16><<<grid, 256>>>(dlist + first, count, dres);
    if (cudaMemcpy(block.data(), dres, size_t(count) * kResults * kRow * 2, cudaMemcpyDeviceToHost)) return 3;
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
      pool.emplace_back([&, t] {
        std::vector<unsigned char> bytes(kRow * 2);
        for (int job = int(t); job < count * kResults; job += int(threads)) {
          const int row = job / kResults, r = job % kResults;
          const uint16_t* w = &block[(size_t(row) * kResults + r) * kRow];
          for (int b = 0; b < kRow; ++b) { bytes[2 * b] = (unsigned char)w[b]; bytes[2 * b + 1] = (unsigned char)(w[b] >> 8); }
          sha256(bytes.data(), bytes.size(), &digests[(size_t(r) * n + first + row) * 32]);
        }
      });
    for (auto& th : pool) th.join();
  }
  if (cudaGetLastError() != cudaSuccess) return 3;
#else
  if (type == "half") rows<__half>(list, digests, threads);
  else rows<__nv_bfloat16>(list, digests, threads);
#endif
  FILE* out = std::fopen(argv[3], "wb");
  return !out || std::fwrite(digests.data(), 1, digests.size(), out) != digests.size() || std::fclose(out);
}
