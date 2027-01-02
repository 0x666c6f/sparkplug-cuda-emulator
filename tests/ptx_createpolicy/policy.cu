// SPDX-License-Identifier: Apache-2.0
// Every createpolicy form that ptxas 13.5 takes for sm_121a, then loads and stores with each word.
// The same source runs on a GB10 (nvcc) and on the emulator (translated inline PTX).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

constexpr unsigned rows = 65536, forms = 12, words = 3 * forms + 2;
struct Row { uint64_t w[words]; };

// Totals where the block size depends on how ptxas compiled the instruction: left out of the rows
// and of the literal panel (the emulator stops on them, register or literal).
__host__ __device__ inline bool folded_differently(uint32_t t) {
  const uint32_t run[13] = {0x80001u, 0x100002u, 0x200003u, 0x400006u, 0x80000bu, 0x1000016u, 0x200002bu,
                            0x4000055u, 0x80000a9u, 0x10000151u, 0x200002a1u, 0x40000541u, 0x80000a81u};
  const uint32_t fold[13] = {0x80001u, 0x100001u, 0x200002u, 0x400003u, 0x800006u, 0x100000bu, 0x2000016u,
                             0x400002cu, 0x8000058u, 0x100000b0u, 0x20000160u, 0x400002c0u, 0x80000580u};
  int a = 0, b = 0;
  for (int k = 0; k < 13; ++k) a += t >= run[k], b += t >= fold[k];
  return a != b;
}

__host__ __device__ inline uint64_t mix(uint64_t z) {
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

struct Case { uint32_t fraction, primary, total; uint64_t address; };

__host__ __device__ inline Case pick(unsigned i) {
  const uint64_t a = mix(i), b = mix(a), c = mix(b);
  Case k{uint32_t(a), uint32_t(b), uint32_t(b >> 32), c};
  // Fractions next to each n / 15.99 and the special values.
  const uint32_t special[] = {0u, 0x80000000u, 1u, 0x007fffffu, 0x00800000u, 0x3f800000u, 0x3f800001u, 0x3f7fffffu,
                              0x40000000u, 0x41800000u, 0x4f800000u, 0x4f7fffffu, 0x4f8000ffu, 0x7f7fffffu, 0x7f800000u,
                              0xff800000u, 0x7fc00000u, 0x7f800001u, 0xffffffffu, 0xbf800000u, 0xbe000000u, 0x3d800000u};
  const unsigned nspecial = sizeof special / sizeof special[0];
  if (i % 4 == 1) {
    const unsigned n = 1 + (i / 4) % 15;
    const float centre = float(n) / 15.99f;
    uint32_t bits;
    memcpy(&bits, &centre, 4);
    k.fraction = bits + uint32_t(int(a >> 40 & 15) - 8);
  } else if (i % 4 == 2) {
    k.fraction = special[(i / 4) % nspecial];
  } else if (i % 4 == 3) {
    k.fraction = uint32_t(a >> 41);  // [0, 2^23): small and subnormal fractions
  }
  // Totals next to each power of two, primaries next to block multiples, all address shapes.
  const unsigned shift = unsigned(c >> 58);
  if (i % 3 == 0) {
    const unsigned p = 11 + unsigned(b % 21);
    k.total = (1u << p) + uint32_t(int(b >> 20 & 0xfff) - 0x800);
  } else if (i % 3 == 1) {
    k.total >>= unsigned(b >> 59);
  }
  if (i % 5 == 0) k.primary = k.total;
  if (i % 5 == 1) k.primary = ((uint32_t(b >> 40) & 127u) << (12 + unsigned(a >> 60))) + uint32_t(int(a >> 32 & 3) - 1);
  if (i % 5 == 2) k.primary >>= unsigned(a >> 59);
  if (i % 7 == 0) k.address >>= shift;
  if (i % 7 == 1) k.address &= ~uint64_t(0xfff);
  if (i % 7 == 2) k.address = ~uint64_t(0) - (k.address >> 40);
  if (i % 11 == 0) k.total = 0;
  while (folded_differently(k.total)) k.total += 4096;
  return k;
}

#define FORM(i, p, s)                                                                                          \
  {                                                                                                            \
    uint64_t r;                                                                                                \
    asm volatile("createpolicy.fractional.L2::" p s ".b64 %0, %1;" : "=l"(r) : "f"(fraction));                 \
    out.w[i] = r;                                                                                              \
    asm volatile("createpolicy.range.L2::" p s ".b64 %0, [%1], %2, %3;"                                        \
                 : "=l"(r) : "l"(k.address), "r"(k.primary), "r"(k.total));                                    \
    out.w[forms + i] = r;                                                                                      \
    asm volatile("createpolicy.range.global.L2::" p s ".b64 %0, [%1], %2, %3;"                                 \
                 : "=l"(r) : "l"(k.address), "r"(k.primary), "r"(k.total));                                    \
    out.w[2 * forms + i] = r;                                                                                  \
  }

__device__ Row make(unsigned i, const uint32_t* data) {
  Row out{};
  const Case k = pick(i);
  float fraction;
  memcpy(&fraction, &k.fraction, 4);
  FORM(0, "evict_last", "")
  FORM(1, "evict_last", ".L2::evict_first")
  FORM(2, "evict_last", ".L2::evict_unchanged")
  FORM(3, "evict_normal", "")
  FORM(4, "evict_normal", ".L2::evict_first")
  FORM(5, "evict_normal", ".L2::evict_unchanged")
#ifdef MUTANT
  FORM(6, "evict_first", ".L2::evict_first")
#else
  FORM(6, "evict_first", "")
#endif
  FORM(7, "evict_first", ".L2::evict_first")
  FORM(8, "evict_first", ".L2::evict_unchanged")
  FORM(9, "evict_unchanged", "")
  FORM(10, "evict_unchanged", ".L2::evict_first")
  FORM(11, "evict_unchanged", ".L2::evict_unchanged")
  uint64_t r;
  asm volatile("createpolicy.cvt.L2.b64 %0, %1;" : "=l"(r) : "l"(k.address));
  out.w[3 * forms] = r;
  // Every word goes to a load and a store with a cache hint; the values show that each was taken.
  uint32_t sum = 0;
  for (unsigned j = 0; j < 3 * forms; ++j) {
    uint32_t v;
    const uint32_t* p = data + (i + j) % 64;
    asm volatile("ld.global.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(out.w[j]));
    sum = sum * 31u + v;
  }
  out.w[3 * forms + 1] = sum;
  return out;
}

// Literal operands, at the edges of each block-size class (outside the totals that depend on the compilation).
template <uint32_t Total>
__device__ uint64_t literal(const void* address) {
  uint64_t r;
  asm volatile("createpolicy.range.global.L2::evict_last.L2::evict_first.b64 %0, [%1], %2, %3;"
               : "=l"(r) : "l"(address), "n"(Total ? 1u : 0u), "n"(Total));
  return r;
}
// Below the folded step, at the run-time step and one past it.
#define T3(fold, run) literal<(fold) - 1>(a), literal<(run)>(a), literal<(run) + 1>(a)
__device__ void literals(const void* a, uint64_t* out) {
  const uint64_t w[] = {
      literal<0>(a), literal<1>(a), literal<4096>(a), T3(0x80001u, 0x80001u), T3(0x100001u, 0x100002u),
      T3(0x200002u, 0x200003u), T3(0x400003u, 0x400006u), T3(0x800006u, 0x80000bu), T3(0x100000bu, 0x1000016u),
      T3(0x2000016u, 0x200002bu), T3(0x400002cu, 0x4000055u), T3(0x8000058u, 0x80000a9u),
      T3(0x100000b0u, 0x10000151u), T3(0x20000160u, 0x200002a1u), T3(0x400002c0u, 0x40000541u),
      T3(0x80000580u, 0x80000a81u), literal<0xffffffffu>(a)};
  static_assert(sizeof w / sizeof w[0] == 3 + 13 * 3 + 1, "literal panel");
  uint64_t r;
  asm volatile("createpolicy.fractional.L2::evict_normal.L2::evict_first.b64 %0;" : "=l"(r));
  out[0] = r;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 0.5;" : "=l"(r));
  out[1] = r;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 0f3d800000;" : "=l"(r));
  out[2] = r;
  asm volatile("createpolicy.fractional.L2::evict_unchanged.L2::evict_first.b64 %0, 0.06251;" : "=l"(r));
  out[3] = r;
  for (unsigned j = 0; j < sizeof w / sizeof w[0]; ++j) out[4 + j] = w[j];
}
constexpr unsigned nliteral = 4 + 3 + 13 * 3 + 1, naddress = 4;
__host__ __device__ inline uint64_t literal_address(unsigned j) {
  const uint64_t a[naddress] = {0, 0x7f1234567000ull, 0xfedc89abcdefull, ~uint64_t(0)};
  return a[j];
}

__global__ void panel(Row* out, const uint32_t* data) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = make(i, data);
}
__global__ void panel_literals(uint64_t* out) {
  for (unsigned j = 0; j < naddress; ++j) literals((const void*)literal_address(j), out + j * nliteral);
}
__global__ void one(uint64_t* out, uint32_t total, uint64_t word, const uint32_t* data) {
  uint64_t r;
  asm volatile("createpolicy.range.L2::evict_last.b64 %0, [%1], 1, %2;" : "=l"(r) : "l"(data), "r"(total));
  out[0] = r;
  uint32_t v;
  asm volatile("ld.global.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v) : "l"(data), "l"(word));
  out[1] = v;
}
__global__ void one_literal(uint64_t* out, const uint32_t* data) {
  uint64_t r;
  asm volatile("createpolicy.range.L2::evict_last.b64 %0, [%1], 1, 0x100001;" : "=l"(r) : "l"(data));
  out[0] = r;
  out[1] = 0;
}
#ifdef __CUDACC__
static void check(cudaError_t result) {
  if (result != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(2);
  }
}
#endif

int main(int argc, char** argv) {
  std::vector<uint32_t> data(64);
  for (unsigned i = 0; i < 64; ++i) data[i] = uint32_t(mix(1000 + i));
  // "band": a register total (argv[2], default 0x100001) whose block size depends on the compilation.
  // "literal": the literal total 0x100001. "word": a load with a word that createpolicy never makes
  // (a GB10 stops it with an illegal instruction).
  const char* mode = argc > 1 ? argv[1] : "";
  const bool band = !strcmp(mode, "band"), word = !strcmp(mode, "word"), lit_band = !strcmp(mode, "literal");
  const uint32_t total = band ? (argc > 2 ? uint32_t(strtoul(argv[2], nullptr, 0)) : 0x100001u) : 0x18000u;
  std::vector<Row> out(rows);
  std::vector<uint64_t> lit(naddress * nliteral), single(2);
#ifdef __CUDACC__
  cudaDeviceProp property{};
  check(cudaGetDeviceProperties(&property, 0));
  printf("%s sm_%d%d runtime %d\n", property.name, property.major, property.minor, CUDART_VERSION);
  if (!strstr(property.name, "GB10") || property.major != 12 || property.minor != 1) return 4;
  uint32_t* device_data;
  check(cudaMalloc(&device_data, 64 * 4));
  check(cudaMemcpy(device_data, data.data(), 64 * 4, cudaMemcpyHostToDevice));
  if (band || word || lit_band) {
    uint64_t* device;
    check(cudaMalloc(&device, 16));
    if (lit_band)
      one_literal<<<1, 1>>>(device, device_data);
    else
      one<<<1, 1>>>(device, total, word ? 0x18e0000000000000ull : 0x12f0000000000000ull, device_data);
    check(cudaGetLastError());
    check(cudaMemcpy(single.data(), device, 16, cudaMemcpyDeviceToHost));
    printf("%016llx %016llx\n", (unsigned long long)single[0], (unsigned long long)single[1]);
    return 0;
  }
  Row* device;
  uint64_t* device_lit;
  check(cudaMalloc(&device, out.size() * sizeof(Row)));
  check(cudaMalloc(&device_lit, lit.size() * 8));
  panel<<<rows / 128, 128>>>(device, device_data);
  panel_literals<<<1, 1>>>(device_lit);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), device, out.size() * sizeof(Row), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(lit.data(), device_lit, lit.size() * 8, cudaMemcpyDeviceToHost));
#else
  alignas(128) static thread_local uint32_t storage[1024];
  emu::shared_region(storage, sizeof storage);
  if (band || word || lit_band) {
    emu::run_grid(1, 1, 0, [&] {
      if (lit_band)
        one_literal(single.data(), data.data());
      else
        one(single.data(), total, word ? 0x18e0000000000000ull : 0x12f0000000000000ull, data.data());
    });
    printf("%016llx %016llx\n", (unsigned long long)single[0], (unsigned long long)single[1]);
    return 0;
  }
  emu::run_grid(rows / 128, 128, 0, [&] { panel(out.data(), data.data()); });
  emu::run_grid(1, 1, 0, [&] { panel_literals(lit.data()); });
#endif
  auto* file = fopen("policy.bin", "wb");
  if (!file || fwrite(out.data(), sizeof(Row), out.size(), file) != out.size() ||
      fwrite(lit.data(), 8, lit.size(), file) != lit.size() || fclose(file))
    return 3;
}
