// bc_cases.cuh: a GB10 reads an array of compressed blocks (BC1, BC2 or BC3, with and without sRGB) of 256 x 64 texels, 64 x 16 blocks, at the
// middle of every texel, as normalized floats without a filter. The blocks are a sweep: every order of the two colors and of the two alphas, equal
// ones, the ends of 5 and 6 bits, every index in every place, and the rest from a fixed random sequence. A line has a run of 8 blocks: the digest of
// the words of their 128 texels, then the four words of each texel of the first one. The file that includes it defines FORMAT as 0 to 5:
// BC1, BC1 sRGB, BC2, BC2 sRGB, BC3, BC3 sRGB.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

constexpr int kBlocksX = 64, kBlocksY = 16, kBlocks = kBlocksX * kBlocksY, kWidth = kBlocksX * 4, kHeight = kBlocksY * 4;
constexpr int kBlockBytes = FORMAT < 2 ? 8 : 16;
#ifndef BLOCK_BYTE
#define BLOCK_BYTE(i, b) (b) // replay.cpp may change a byte
#endif

static uint32_t g_random = 0x9e3779b9u;
static uint32_t next_random() { // xorshift32
  g_random ^= g_random << 13, g_random ^= g_random >> 17, g_random ^= g_random << 5;
  return g_random;
}
static void put16(unsigned char* p, unsigned v) { p[0] = (unsigned char)v, p[1] = (unsigned char)(v >> 8); }
static void put32(unsigned char* p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (unsigned char)(v >> (8 * i)); }
// The 8 bytes of colors of block n: two colors of 5, 6 and 5 bits and 16 indices of 2 bits.
static void colors(unsigned char* p, int n) {
  static const unsigned ends[] = {0x0000, 0xffff, 0xf800, 0x07e0, 0x001f, 0x0821, 0x8410, 0x7bef};
  unsigned c0 = next_random() & 0xffff, c1 = next_random() & 0xffff;
  uint32_t indices = next_random();
  if (n < 64) c0 = ends[n % 8], c1 = ends[n / 8];          // every pair of ends, both orders and equal ones
  else if (n < 96) c1 = c0 + (n % 2 ? 1 : 0);              // equal colors, and next to each other
  if (n >= 96 && n < 112) indices = 0x55555555u * ((n - 96) % 4); // the same index everywhere
  if (n >= 112 && n < 128) indices = 0xe4e4e4e4u >> ((n - 112) % 4 * 2) | 0x1b1b1b1bu << (8 - (n - 112) % 4 * 2); // every index in every place
  put16(p, c0), put16(p + 2, c1), put32(p + 4, indices);
}
// The 8 bytes of alphas of block n: of BC2 16 alphas of 4 bits, of BC3 two alphas of 8 bits and 16 indices of 3 bits.
static void alphas(unsigned char* p, int n) {
  for (int i = 0; i < 8; i++) p[i] = (unsigned char)next_random();
#if FORMAT >= 4
  static const unsigned char ends[] = {0, 255, 1, 254, 127, 128};
  if (n < 36) p[0] = ends[n % 6], p[1] = ends[n / 6];
  else if (n < 52) p[1] = (unsigned char)(p[0] + (n % 2 ? 0 : 1));
  if (n >= 52 && n < 68) { // the same index everywhere, then every index in every place
    const uint64_t index = (uint64_t)((n - 52) % 8);
    uint64_t bits = 0;
    for (int i = 0; i < 16; i++) bits |= (n < 60 ? index : (index + (uint64_t)i) % 8) << (3 * i);
    for (int i = 0; i < 6; i++) p[2 + i] = (unsigned char)(bits >> (8 * i));
  }
#else
  if (n < 16)
    for (int i = 0; i < 8; i++) p[i] = (unsigned char)((n * 0x11 + i * 0x22) & 0xff); // each value of 4 bits in each place
#endif
}
static void make_blocks(unsigned char* blocks) {
  for (int n = 0; n < kBlocks; n++) {
    unsigned char* p = blocks + n * kBlockBytes;
    if (kBlockBytes == 16) alphas(p, n), colors(p + 8, n);
    else colors(p, n);
    for (int b = 0; b < kBlockBytes; b++) p[b] = (unsigned char)BLOCK_BYTE(n * kBlockBytes + b, p[b]);
  }
}
static unsigned long long digest(const void* bytes, size_t n) {
  unsigned long long h = 0xcbf29ce484222325ull; // FNV-1a
  for (size_t i = 0; i < n; i++) h = (h ^ ((const unsigned char*)bytes)[i]) * 0x100000001b3ull;
  return h;
}
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}

#ifdef __CUDACC__
__global__ void read_all(cudaTextureObject_t t, uint4* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < kWidth * kHeight) out[i] = tex2D<uint4>(t, i % kWidth + 0.5f, i / kWidth + 0.5f);
}
// the words of every texel, as a GB10 reads them
static void texels(const unsigned char* blocks, uint4* words) {
  static const cudaChannelFormatKind kinds[] = {cudaChannelFormatKindUnsignedBlockCompressed1, cudaChannelFormatKindUnsignedBlockCompressed1SRGB,
                                                cudaChannelFormatKindUnsignedBlockCompressed2, cudaChannelFormatKindUnsignedBlockCompressed2SRGB,
                                                cudaChannelFormatKindUnsignedBlockCompressed3, cudaChannelFormatKindUnsignedBlockCompressed3SRGB};
  const cudaChannelFormatDesc c = cudaCreateChannelDesc(8, 8, 8, 8, kinds[FORMAT]);
  cudaArray_t a;
  ok(cudaMallocArray(&a, &c, kWidth, kHeight), "cudaMallocArray");
  cudaMemcpy3DParms p; // the extent in texels, the pitch in bytes of a row of blocks
  memset(&p, 0, sizeof p);
  p.srcPtr = make_cudaPitchedPtr((void*)blocks, kBlocksX * kBlockBytes, kBlocksX * kBlockBytes, kBlocksY);
  p.dstArray = a, p.extent = make_cudaExtent(kWidth, kHeight, 1), p.kind = cudaMemcpyHostToDevice;
  ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypeArray, r.res.array.array = a;
  cudaTextureDesc t;
  memset(&t, 0, sizeof t);
  t.readMode = cudaReadModeNormalizedFloat, t.sRGB = FORMAT % 2;
  cudaTextureObject_t o;
  ok(cudaCreateTextureObject(&o, &r, &t, nullptr), "cudaCreateTextureObject");
  uint4* out;
  ok(cudaMalloc(&out, kWidth * kHeight * sizeof(uint4)), "cudaMalloc");
  read_all<<<kWidth * kHeight / 256, 256>>>(o, out);
  ok(cudaDeviceSynchronize(), "read_all");
  ok(cudaMemcpy(words, out, kWidth * kHeight * sizeof(uint4), cudaMemcpyDeviceToHost), "cudaMemcpy");
}
#else
void texels(const unsigned char* blocks, uint4* words); // replay.cpp: the decoder of the emulator
#endif

int main() {
  static unsigned char blocks[kBlocks * 16];
  static uint4 words[kWidth * kHeight];
  make_blocks(blocks);
  texels(blocks, words);
  for (int first = 0; first < kBlocks; first += 8) {
    uint4 run[8][16];
    for (int b = 0; b < 8; b++)
      for (int i = 0; i < 16; i++) {
        const int n = first + b, x = n % kBlocksX * 4 + i % 4, y = n / kBlocksX * 4 + i / 4;
        run[b][i] = words[y * kWidth + x];
      }
    printf("%d blocks%d %016llx", first / 8, first, digest(run, sizeof run));
    for (const uint4& v : run[0]) printf(" %08x %08x %08x %08x", v.x, v.y, v.z, v.w);
    printf("\n");
  }
  return 0;
}
