// SPDX-License-Identifier: Apache-2.0
// The members of CUDA's FP16 and BF16 classes that no other test reads: the four default constructors, as T{} (value-initialized:
// CUDA gives +0), and the volatile assignment from a volatile raw, read back through operator T##_raw() const volatile, for each of
// the 65,536 codes. The same source for nvcc on a GB10 and for the emulator; it prints the same lines on both.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

#define CK(x) do { if ((x) != cudaSuccess) { std::fprintf(stderr, "cuda error at line %d\n", __LINE__); return 3; } } while (0)

struct Out { uint32_t defaults[4]; uint16_t half_back[65536]; uint16_t bf16_back[65536]; };

__global__ void probe(Out* o) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) {
    const __half a{}; const __half2 b{}; const __nv_bfloat16 c{}; const __nv_bfloat162 d{};
    uint16_t s; uint32_t w;
    memcpy(&s, &a, 2); o->defaults[0] = s;
    memcpy(&w, &b, 4); o->defaults[1] = w;
    memcpy(&s, &c, 2); o->defaults[2] = s;
    memcpy(&w, &d, 4); o->defaults[3] = w;
  }
  if (i < 65536) {
    volatile __half_raw hr; hr.x = static_cast<unsigned short>(i);
    volatile __half h; h = hr;                  // __half::operator=(const volatile __half_raw&) volatile
    const __half_raw hb = h;                    // __half::operator __half_raw() const volatile
    o->half_back[i] = hb.x;
    volatile __nv_bfloat16_raw br; br.x = static_cast<unsigned short>(i);
    volatile __nv_bfloat16 b; b = br;           // __nv_bfloat16::operator=(const volatile __nv_bfloat16_raw&) volatile
    const __nv_bfloat16_raw bb = b;             // __nv_bfloat16::operator __nv_bfloat16_raw() const volatile
    o->bf16_back[i] = bb.x;
  }
}

static uint64_t fnv(const uint16_t* p, unsigned n) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned k = 0; k < n; ++k) for (int s = 0; s < 16; s += 8) { h ^= (p[k] >> s) & 0xFF; h *= 1099511628211ull; }
  return h;
}

int main() {
  Out* d; CK(cudaMalloc(&d, sizeof(Out))); CK(cudaMemset(d, 0xA5, sizeof(Out)));   // a value-initialization that does nothing shows
  const cudaLaunchConfig_t cfg{dim3(256, 1, 1), dim3(256, 1, 1), 0, nullptr, nullptr, 0};
  CK(cudaLaunchKernelEx(&cfg, probe, d));
  CK(cudaDeviceSynchronize());
  static Out h; CK(cudaMemcpy(&h, d, sizeof(Out), cudaMemcpyDeviceToHost));
  std::printf("__half{} %04x\n__half2{} %08x\n__nv_bfloat16{} %04x\n__nv_bfloat162{} %08x\n",
              unsigned(h.defaults[0]), unsigned(h.defaults[1]), unsigned(h.defaults[2]), unsigned(h.defaults[3]));
  for (int t = 0; t < 2; ++t) {
    const uint16_t* back = t ? h.bf16_back : h.half_back;
    unsigned same = 0, first = 65536;
    for (unsigned k = 0; k < 65536; ++k) { if (back[k] == k) ++same; else if (first == 65536) first = k; }
    std::printf("%s volatile = volatile raw: %u of 65536 codes back unchanged, first other %u, fnv1a64 %016llx\n",
                t ? "__nv_bfloat16" : "__half", same, first, (unsigned long long)fnv(back, 65536));
  }
  CK(cudaFree(d));
  return 0;
}
