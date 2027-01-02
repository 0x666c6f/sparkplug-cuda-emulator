// SPDX-License-Identifier: Apache-2.0
// __hdiv and __h2div of __half and __nv_bfloat16 over every ordered pair of 16-bit words: the same source for nvcc and for the emulator.
//   allpairs ROWS OUT   ROWS: a text file of first words a (one per line, or "all"); OUT: for each of the 6 results and each a,
//                       the SHA-256 of the 65,536 results of a with b = 0 .. 65535 as little-endian words (32 bytes), result after result.
// Results: hdiv_half, h2div_half_lo, h2div_half_hi, hdiv_bf16, h2div_bf16_lo, h2div_bf16_hi. __h2div gets (a, b) in its low lane and
// (P(a), Q(b)) in its high lane, two odd affine permutations modulo 65,536, so each lane sees every ordered pair once.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

constexpr int kResults = 6, kRow = 65536;
__host__ __device__ constexpr uint32_t P(uint32_t a) { return (a * 40503u + 17u) & 65535u; }
__host__ __device__ constexpr uint32_t Q(uint32_t b) { return (b * 109u + 12345u) & 65535u; }

// The 6 results of the pair (a, b) into out[0..5].
__host__ __device__ inline void answers(uint32_t a, uint32_t b, uint16_t* out) {
  const __half ha = __ushort_as_half((unsigned short)a), hb = __ushort_as_half((unsigned short)b);
  out[0] = __half_as_ushort(__hdiv(ha, hb));
  const __half2 h2 = __h2div(__halves2half2(ha, __ushort_as_half((unsigned short)P(a))), __halves2half2(hb, __ushort_as_half((unsigned short)Q(b))));
  out[1] = __half_as_ushort(__low2half(h2));
  out[2] = __half_as_ushort(__high2half(h2));
  const __nv_bfloat16 ba = __ushort_as_bfloat16((unsigned short)a), bb = __ushort_as_bfloat16((unsigned short)b);
  out[3] = __bfloat16_as_ushort(__hdiv(ba, bb));
  const __nv_bfloat162 b2 = __h2div(__halves2bfloat162(ba, __ushort_as_bfloat16((unsigned short)P(a))),
                                    __halves2bfloat162(bb, __ushort_as_bfloat16((unsigned short)Q(b))));
  out[4] = __bfloat16_as_ushort(__low2bfloat16(b2));
  out[5] = __bfloat16_as_ushort(__high2bfloat16(b2));
#ifdef FAULT_FLIP  // one result bit changed in each of the 6 results: the pair (0x3C00, 0x4000), whose row is in the CTest subset
  if (a == 0x3C00 && b == 0x4000)
    for (int r = 0; r < kResults; ++r) out[r] ^= 1;
#endif
#ifdef FAULT_SWAP  // the lanes of __h2div exchanged
  const uint16_t l1 = out[1], l4 = out[4];
  out[1] = out[2]; out[2] = l1; out[4] = out[5]; out[5] = l4;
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
// One block of rows: results[r][row][b] for the rows first .. first + count - 1 of the list.
__global__ void rows_kernel(const uint32_t* list, int count, uint16_t* results) {
  const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= uint64_t(count) * kRow) return;
  const uint32_t row = uint32_t(i / kRow), b = uint32_t(i % kRow);
  uint16_t out[kResults];
  answers(list[row], b, out);
  for (int r = 0; r < kResults; ++r) results[(uint64_t(r) * count + row) * kRow + b] = out[r];
}
#endif

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  std::vector<uint32_t> list;
  FILE* in = std::fopen(argv[1], "r");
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
  const int chunk = 256;  // rows at a time
  std::vector<uint16_t> results(size_t(kResults) * chunk * kRow);
#ifdef __CUDACC__
  uint32_t* dlist; uint16_t* dres;
  if (cudaMalloc(&dlist, n * 4) || cudaMalloc(&dres, results.size() * 2) || cudaMemcpy(dlist, list.data(), n * 4, cudaMemcpyHostToDevice)) return 3;
#endif
  for (int first = 0; first < n; first += chunk) {
    const int count = n - first < chunk ? n - first : chunk;
#ifdef __CUDACC__
    rows_kernel<<<unsigned((uint64_t(count) * kRow + 255) / 256), 256>>>(dlist + first, count, dres);
    if (cudaMemcpy(results.data(), dres, size_t(kResults) * count * kRow * 2, cudaMemcpyDeviceToHost)) return 3;
#else
    {
      std::vector<std::thread> pool;
      for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
          uint16_t out[kResults];
          for (int row = int(t); row < count; row += int(threads))
            for (uint32_t b = 0; b < uint32_t(kRow); ++b) {
              answers(list[first + row], b, out);
              for (int r = 0; r < kResults; ++r) results[(size_t(r) * count + row) * kRow + b] = out[r];
            }
        });
      for (auto& th : pool) th.join();
    }
#endif
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
      pool.emplace_back([&, t] {
        for (int job = int(t); job < kResults * count; job += int(threads)) {
          const int r = job / count, row = job % count;
          unsigned char bytes[kRow * 2];
          const uint16_t* w = &results[(size_t(r) * count + row) * kRow];
          for (int b = 0; b < kRow; ++b) { bytes[2 * b] = (unsigned char)w[b]; bytes[2 * b + 1] = (unsigned char)(w[b] >> 8); }
          sha256(bytes, sizeof bytes, &digests[(size_t(r) * n + first + row) * 32]);
        }
      });
    for (auto& th : pool) th.join();
  }
#ifdef __CUDACC__
  if (cudaGetLastError() != cudaSuccess) return 3;
#endif
  FILE* out = std::fopen(argv[2], "wb");
  return !out || std::fwrite(digests.data(), 1, digests.size(), out) != digests.size() || std::fclose(out);
}
