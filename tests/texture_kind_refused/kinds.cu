// The kinds of CUDA a GB10 does not read through a texture: none, NV12, the 14 block-compressed ones, the 14 packed, semi-planar and planar ones,
// and numbers that are no kind (-1, 46): made with their own channels and others, over linear memory, pitched memory, planes, layers and levels.
// See ../texture/object_cases.cuh for the lines.
#include "../texture/object_cases.cuh"

static void cases() {
  int kinds[40], n = 0;
  kinds[n++] = -1, kinds[n++] = cudaChannelFormatKindNone, kinds[n++] = cudaChannelFormatKindNV12;
  for (int k = cudaChannelFormatKindUnsignedBlockCompressed1; k <= cudaChannelFormatKindUnsignedBlockCompressed7SRGB; k++) kinds[n++] = k;
  for (int k = cudaChannelFormatKindUnsigned8Packed422; k <= cudaChannelFormatKindUnsigned16Planar444; k++) kinds[n++] = k;
  kinds[n++] = 46;
  kind_cases(kinds, n);
  const cudaChannelFormatDesc named[] = {
      cudaCreateChannelDescNV12(), cudaCreateChannelDesc<cudaChannelFormatKindNV12>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed1>(),
      cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed1SRGB>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed2>(),
      cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed2SRGB>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed3>(),
      cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed3SRGB>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed4>(),
      cudaCreateChannelDesc<cudaChannelFormatKindSignedBlockCompressed4>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed5>(),
      cudaCreateChannelDesc<cudaChannelFormatKindSignedBlockCompressed5>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed6H>(),
      cudaCreateChannelDesc<cudaChannelFormatKindSignedBlockCompressed6H>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed7>(),
      cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed7SRGB>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsigned8Packed422>(),
      cudaCreateChannelDesc<cudaChannelFormatKindUnsigned8Packed444>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsigned8SemiPlanar420>(),
      cudaCreateChannelDesc<cudaChannelFormatKindUnsigned16SemiPlanar420>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsigned8SemiPlanar422>(),
      cudaCreateChannelDesc<cudaChannelFormatKindUnsigned16SemiPlanar422>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsigned8SemiPlanar444>(),
      cudaCreateChannelDesc<cudaChannelFormatKindUnsigned16SemiPlanar444>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsigned8Planar420>(),
      cudaCreateChannelDesc<cudaChannelFormatKindUnsigned16Planar420>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsigned8Planar422>(),
      cudaCreateChannelDesc<cudaChannelFormatKindUnsigned16Planar422>(), cudaCreateChannelDesc<cudaChannelFormatKindUnsigned8Planar444>(),
      cudaCreateChannelDesc<cudaChannelFormatKindUnsigned16Planar444>(), cudaCreateChannelDesc<cudaChannelFormatKindNone>()};
  for (const auto& c : named) say("cudaCreateChannelDesc %d,%d,%d,%d,%d\n", c.x, c.y, c.z, c.w, (int)c.f);
}

int main() {
  setup();
  cases();
  return 0;
}
