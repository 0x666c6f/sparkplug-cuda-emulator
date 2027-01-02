// SPDX-License-Identifier: Apache-2.0
// One thread runs every spelling of weak.cu; the records go to weak.bin. Shared, local and constant memory start
// as the first 4,096 input bytes; shared and local memory have a 32-byte scratch behind them.
#include WEAK

constexpr unsigned input_bytes = 8192, copy_bytes = 4096, space_bytes = copy_bytes + 32;

#ifdef __CUDACC__
__constant__ unsigned char bank[copy_bytes];
#else
alignas(32) static unsigned char bank[copy_bytes];
#endif

__global__ void run(const unsigned char* in, unsigned char* out, unsigned char* shared_base) {
#ifdef __CUDACC__
  extern __shared__ __align__(32) unsigned char dynamic[];
  unsigned char* sh = dynamic;
  (void)shared_base;
#else
  unsigned char* sh = shared_base;
  ::emu::ptx::Region constant(::emu::ptx::Space::constant, bank, sizeof bank, 0x2000);
#endif
  alignas(32) unsigned char lo[space_bytes];
  memcpy(sh, in, copy_bytes);
  memcpy(lo, in, copy_bytes);
  Windows a;
  a.shared = __cvta_generic_to_shared(sh);
#ifdef __CUDACC__
  asm volatile("cvta.to.local.u64 %0, %1;" : "=l"(a.local) : "l"(uint64_t(lo)));
#else
  a.local = emu::to_local(lo);  // the emulator's cvta.to.local takes only a bound region
#endif
  asm volatile("cvta.to.const.u64 %0, %1;" : "=l"(a.konst) : "l"(uint64_t(bank)));
  all_parts(in, out, sh, lo, a);
}

int main() {
  // Aligned as cudaMalloc's memory is, so that every access is aligned to its size.
  const size_t out_bytes = size_t(spellings) * record;
  auto* in = static_cast<unsigned char*>(aligned_alloc(256, input_bytes));
  auto* out = static_cast<unsigned char*>(aligned_alloc(256, (out_bytes + 255) / 256 * 256));
  if (!in || !out) return 2;
  memset(out, 0xa5, out_bytes);
  uint64_t z = 0x243f6a8885a308d3ull;
  for (unsigned i = 0; i < input_bytes; ++i) {
    z ^= z << 13, z ^= z >> 7, z ^= z << 17;
    in[i] = uint8_t(z >> 24);
  }
#ifdef __CUDACC__
  unsigned char *din, *dout;
  if (cudaMalloc(&din, input_bytes) || cudaMalloc(&dout, out_bytes)) return 2;
  cudaMemcpy(din, in, input_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dout, out, out_bytes, cudaMemcpyHostToDevice);
  if (cudaMemcpyToSymbol(bank, in, copy_bytes)) return 2;
  run<<<1, 1, space_bytes>>>(din, dout, nullptr);
  if (const cudaError_t e = cudaDeviceSynchronize()) {
    fprintf(stderr, "%s\n", cudaGetErrorString(e));
    return 2;
  }
  cudaMemcpy(out, dout, out_bytes, cudaMemcpyDeviceToHost);
#else
  memcpy(bank, in, copy_bytes);
  alignas(256) static unsigned char storage[2 * space_bytes];  // room for the emulator's guard behind the block's bytes
  emu::shared_region(storage, sizeof storage);
  emu::run_grid(1, 1, space_bytes, [&] { run(in, out, storage); });
#endif
  FILE* f = fopen("weak.bin", "wb");
  return !f || fwrite(out, 1, out_bytes, f) != out_bytes || fclose(f) ? 3 : 0;
}
