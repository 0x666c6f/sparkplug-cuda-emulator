/* channel_descriptor.h — in place of the toolkit's: the format of a texel by the name of its type, or of its kind. */
#ifndef CUDA_EMU_CHANNEL_DESCRIPTOR_H
#define CUDA_EMU_CHANNEL_DESCRIPTOR_H

#include "texture_types.h"
#include "vector_types.h"

template <class T> inline cudaChannelFormatDesc cudaCreateChannelDesc() { return cudaCreateChannelDesc(0, 0, 0, 0, cudaChannelFormatKindNone); }
#define CUDA_EMU_CHANNEL(T, bits, count, kind)                              \
  template <> inline cudaChannelFormatDesc cudaCreateChannelDesc<T>() {     \
    return cudaCreateChannelDesc(bits, count > 1 ? bits : 0, count > 2 ? bits : 0, count > 2 ? bits : 0, cudaChannelFormatKind##kind); \
  }
#define CUDA_EMU_CHANNELS(T, V, bits, kind) \
  CUDA_EMU_CHANNEL(T, bits, 1, kind)        \
  CUDA_EMU_CHANNEL(V##1, bits, 1, kind)     \
  CUDA_EMU_CHANNEL(V##2, bits, 2, kind)     \
  CUDA_EMU_CHANNEL(V##4, bits, 4, kind)
#ifdef __CHAR_UNSIGNED__
CUDA_EMU_CHANNEL(char, 8, 1, Unsigned)
#else
CUDA_EMU_CHANNEL(char, 8, 1, Signed)
#endif
CUDA_EMU_CHANNELS(signed char, char, 8, Signed)
CUDA_EMU_CHANNELS(unsigned char, uchar, 8, Unsigned)
CUDA_EMU_CHANNELS(short, short, 16, Signed)
CUDA_EMU_CHANNELS(unsigned short, ushort, 16, Unsigned)
CUDA_EMU_CHANNELS(int, int, 32, Signed)
CUDA_EMU_CHANNELS(unsigned int, uint, 32, Unsigned)
CUDA_EMU_CHANNELS(float, float, 32, Float)
#undef CUDA_EMU_CHANNELS
#undef CUDA_EMU_CHANNEL

static inline cudaChannelFormatDesc cudaCreateChannelDescHalf() { return cudaCreateChannelDesc(16, 0, 0, 0, cudaChannelFormatKindFloat); }
static inline cudaChannelFormatDesc cudaCreateChannelDescHalf1() { return cudaCreateChannelDesc(16, 0, 0, 0, cudaChannelFormatKindFloat); }
static inline cudaChannelFormatDesc cudaCreateChannelDescHalf2() { return cudaCreateChannelDesc(16, 16, 0, 0, cudaChannelFormatKindFloat); }
static inline cudaChannelFormatDesc cudaCreateChannelDescHalf4() { return cudaCreateChannelDesc(16, 16, 16, 16, cudaChannelFormatKindFloat); }

/* The formats of CUDA by their kind, with the channels CUDA gives each. */
static inline cudaChannelFormatDesc cudaCreateChannelDescNV12() { return cudaCreateChannelDesc(8, 8, 8, 0, cudaChannelFormatKindNV12); }
template <cudaChannelFormatKind> inline cudaChannelFormatDesc cudaCreateChannelDesc() { return cudaCreateChannelDesc(0, 0, 0, 0, cudaChannelFormatKindNone); }
#define CUDA_EMU_KIND(kind, x, y, z, w) \
  template <> inline cudaChannelFormatDesc cudaCreateChannelDesc<cudaChannelFormatKind##kind>() { return cudaCreateChannelDesc(x, y, z, w, cudaChannelFormatKind##kind); }
CUDA_EMU_KIND(SignedNormalized8X1, 8, 0, 0, 0)
CUDA_EMU_KIND(SignedNormalized8X2, 8, 8, 0, 0)
CUDA_EMU_KIND(SignedNormalized8X4, 8, 8, 8, 8)
CUDA_EMU_KIND(UnsignedNormalized8X1, 8, 0, 0, 0)
CUDA_EMU_KIND(UnsignedNormalized8X2, 8, 8, 0, 0)
CUDA_EMU_KIND(UnsignedNormalized8X4, 8, 8, 8, 8)
CUDA_EMU_KIND(SignedNormalized16X1, 16, 0, 0, 0)
CUDA_EMU_KIND(SignedNormalized16X2, 16, 16, 0, 0)
CUDA_EMU_KIND(SignedNormalized16X4, 16, 16, 16, 16)
CUDA_EMU_KIND(UnsignedNormalized16X1, 16, 0, 0, 0)
CUDA_EMU_KIND(UnsignedNormalized16X2, 16, 16, 0, 0)
CUDA_EMU_KIND(UnsignedNormalized16X4, 16, 16, 16, 16)
CUDA_EMU_KIND(NV12, 8, 8, 8, 0)
CUDA_EMU_KIND(UnsignedNormalized1010102, 10, 10, 10, 2)
CUDA_EMU_KIND(UnsignedBlockCompressed1, 8, 8, 8, 8)
CUDA_EMU_KIND(UnsignedBlockCompressed1SRGB, 8, 8, 8, 8)
CUDA_EMU_KIND(UnsignedBlockCompressed2, 8, 8, 8, 8)
CUDA_EMU_KIND(UnsignedBlockCompressed2SRGB, 8, 8, 8, 8)
CUDA_EMU_KIND(UnsignedBlockCompressed3, 8, 8, 8, 8)
CUDA_EMU_KIND(UnsignedBlockCompressed3SRGB, 8, 8, 8, 8)
CUDA_EMU_KIND(UnsignedBlockCompressed4, 8, 0, 0, 0)
CUDA_EMU_KIND(SignedBlockCompressed4, 8, 0, 0, 0)
CUDA_EMU_KIND(UnsignedBlockCompressed5, 8, 8, 0, 0)
CUDA_EMU_KIND(SignedBlockCompressed5, 8, 8, 0, 0)
CUDA_EMU_KIND(UnsignedBlockCompressed6H, 16, 16, 16, 0)
CUDA_EMU_KIND(SignedBlockCompressed6H, 16, 16, 16, 0)
CUDA_EMU_KIND(UnsignedBlockCompressed7, 8, 8, 8, 8)
CUDA_EMU_KIND(UnsignedBlockCompressed7SRGB, 8, 8, 8, 8)
CUDA_EMU_KIND(Unsigned8Packed422, 8, 8, 8, 8)
CUDA_EMU_KIND(Unsigned8Packed444, 8, 8, 8, 8)
CUDA_EMU_KIND(Unsigned8SemiPlanar420, 8, 8, 8, 0)
CUDA_EMU_KIND(Unsigned16SemiPlanar420, 16, 16, 16, 0)
CUDA_EMU_KIND(Unsigned8SemiPlanar422, 8, 8, 8, 0)
CUDA_EMU_KIND(Unsigned16SemiPlanar422, 16, 16, 16, 0)
CUDA_EMU_KIND(Unsigned8SemiPlanar444, 8, 8, 8, 0)
CUDA_EMU_KIND(Unsigned16SemiPlanar444, 16, 16, 16, 0)
CUDA_EMU_KIND(Unsigned8Planar420, 8, 8, 8, 0)
CUDA_EMU_KIND(Unsigned16Planar420, 16, 16, 16, 0)
CUDA_EMU_KIND(Unsigned8Planar422, 8, 8, 8, 0)
CUDA_EMU_KIND(Unsigned16Planar422, 16, 16, 16, 0)
CUDA_EMU_KIND(Unsigned8Planar444, 8, 8, 8, 0)
CUDA_EMU_KIND(Unsigned16Planar444, 16, 16, 16, 0)
#undef CUDA_EMU_KIND

#endif
