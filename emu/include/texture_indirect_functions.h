/* texture_indirect_functions.h — in place of the toolkit's: the reads of texture objects, as CUDA 13.5 declares them.
 *
 * The type of the result only names registers: a read gives four 32-bit words, whatever the texture holds, and T takes the low bits
 * of as many as it has. As in CUDA it does not compile for a type of three elements, of FP16 or of 64 bits. */
#ifndef CUDA_EMU_TEXTURE_INDIRECT_FUNCTIONS_H
#define CUDA_EMU_TEXTURE_INDIRECT_FUNCTIONS_H

#if defined(CUDA_EMU_CUDA_RUNTIME_H) && !defined(CUDA_EMU_ENABLE_VECTORS) /* its few vector types are not CUDA's in size and alignment */
#warning "no texture functions: define CUDA_EMU_ENABLE_TEXTURES for the whole build"
#else

#include <stdint.h>
#include <string.h>

#include "../texture.h"
#include "vector_functions.h"
#include "cuda_runtime.h"

template <typename T> struct __nv_itex_trait {};
#define CUDA_EMU_TEXTURE_TYPE(T, E, N)                   \
  template <> struct __nv_itex_trait<T> {                \
    typedef void type;                                   \
    typedef E element;                                   \
    static constexpr int count = N;                      \
  };
#define CUDA_EMU_TEXTURE_TYPES(E, V) \
  CUDA_EMU_TEXTURE_TYPE(E, E, 1)     \
  CUDA_EMU_TEXTURE_TYPE(V##1, E, 1)  \
  CUDA_EMU_TEXTURE_TYPE(V##2, E, 2)  \
  CUDA_EMU_TEXTURE_TYPE(V##4, E, 4)
CUDA_EMU_TEXTURE_TYPE(char, char, 1)
CUDA_EMU_TEXTURE_TYPES(signed char, char)
CUDA_EMU_TEXTURE_TYPES(unsigned char, uchar)
CUDA_EMU_TEXTURE_TYPES(short, short)
CUDA_EMU_TEXTURE_TYPES(unsigned short, ushort)
CUDA_EMU_TEXTURE_TYPES(int, int)
CUDA_EMU_TEXTURE_TYPES(unsigned int, uint)
CUDA_EMU_TEXTURE_TYPES(float, float)
#undef CUDA_EMU_TEXTURE_TYPES
#undef CUDA_EMU_TEXTURE_TYPE

namespace emu {
template <class T>
inline void take_texel(T* out, cudaTextureObject_t object, const TextureRead& read, bool* resident = nullptr) {
  typedef typename __nv_itex_trait<T>::element E;
  const Texel t = read_texture(object, read);
  if (resident) *resident = t.resident;
  E e[__nv_itex_trait<T>::count];
  static_assert(sizeof e == sizeof(T), "elements side by side");
  for (int i = 0; i < __nv_itex_trait<T>::count; i++) memcpy(&e[i], &t.word[i], sizeof(E)); // the low bits: little-endian
  memcpy(static_cast<void*>(out), e, sizeof e);
}
/* nvcc 13.5 builds texCubemapLayeredGrad<short> (and only that type: not short1, unsigned short or any other, and not texCubemapGrad) with dPdx.y in place of dPdy.z in the
 * tex.grad.acube instruction; a GB10 then reads with it. tests/texture_texcubemaplayeredgrad_types holds it to a GB10. */
template <class T> struct cube_layers_grad_takes_dpdx_y { static constexpr bool value = false; };
template <> struct cube_layers_grad_takes_dpdx_y<short> { static constexpr bool value = true; };
inline void derivative(float (&to)[3], float d) { to[0] = d; }
inline void derivative(float (&to)[3], float2 d) { to[0] = d.x, to[1] = d.y; }
inline void derivative(float (&to)[3], float4 d) { to[0] = d.x, to[1] = d.y, to[2] = d.z; }
} // namespace emu
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "a texel's low bits come first");

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex1Dfetch(T* ptr, cudaTextureObject_t obj, int x) {
  emu::TextureRead r{emu::Shape::Fetch};
  r.layer = x;
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex1Dfetch(cudaTextureObject_t texObject, int x) {
  T ret;
  tex1Dfetch(&ret, texObject, x);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex1D(T* ptr, cudaTextureObject_t obj, float x) {
  emu::TextureRead r{emu::Shape::D1, emu::Detail::Base, {x}};
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex1D(cudaTextureObject_t texObject, float x) {
  T ret;
  tex1D(&ret, texObject, x);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex2D(T* ptr, cudaTextureObject_t obj, float x, float y) {
  emu::TextureRead r{emu::Shape::D2, emu::Detail::Base, {x, y}};
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex2D(cudaTextureObject_t texObject, float x, float y) {
  T ret;
  tex2D(&ret, texObject, x, y);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex2D(T* ptr, cudaTextureObject_t obj, float x, float y, bool* isResident) {
  emu::TextureRead r{emu::Shape::D2, emu::Detail::Base, {x, y}};
  emu::take_texel(ptr, obj, r, isResident);
}
template <class T>
static __device__ T tex2D(cudaTextureObject_t texObject, float x, float y, bool* isResident) {
  T ret;
  tex2D(&ret, texObject, x, y, isResident);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex3D(T* ptr, cudaTextureObject_t obj, float x, float y, float z) {
  emu::TextureRead r{emu::Shape::D3, emu::Detail::Base, {x, y, z}};
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex3D(cudaTextureObject_t texObject, float x, float y, float z) {
  T ret;
  tex3D(&ret, texObject, x, y, z);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex3D(T* ptr, cudaTextureObject_t obj, float x, float y, float z, bool* isResident) {
  emu::TextureRead r{emu::Shape::D3, emu::Detail::Base, {x, y, z}};
  emu::take_texel(ptr, obj, r, isResident);
}
template <class T>
static __device__ T tex3D(cudaTextureObject_t texObject, float x, float y, float z, bool* isResident) {
  T ret;
  tex3D(&ret, texObject, x, y, z, isResident);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex1DLayered(T* ptr, cudaTextureObject_t obj, float x, int layer) {
  emu::TextureRead r{emu::Shape::Layered1, emu::Detail::Base, {x}};
  r.layer = layer;
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex1DLayered(cudaTextureObject_t texObject, float x, int layer) {
  T ret;
  tex1DLayered(&ret, texObject, x, layer);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex2DLayered(T* ptr, cudaTextureObject_t obj, float x, float y, int layer) {
  emu::TextureRead r{emu::Shape::Layered2, emu::Detail::Base, {x, y}};
  r.layer = layer;
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex2DLayered(cudaTextureObject_t texObject, float x, float y, int layer) {
  T ret;
  tex2DLayered(&ret, texObject, x, y, layer);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex2DLayered(T* ptr, cudaTextureObject_t obj, float x, float y, int layer, bool* isResident) {
  emu::TextureRead r{emu::Shape::Layered2, emu::Detail::Base, {x, y}};
  r.layer = layer;
  emu::take_texel(ptr, obj, r, isResident);
}
template <class T>
static __device__ T tex2DLayered(cudaTextureObject_t texObject, float x, float y, int layer, bool* isResident) {
  T ret;
  tex2DLayered(&ret, texObject, x, y, layer, isResident);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex1DLod(T* ptr, cudaTextureObject_t obj, float x, float level) {
  emu::TextureRead r{emu::Shape::D1, emu::Detail::Level, {x}};
  r.level = level;
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex1DLod(cudaTextureObject_t texObject, float x, float level) {
  T ret;
  tex1DLod(&ret, texObject, x, level);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex2DLod(T* ptr, cudaTextureObject_t obj, float x, float y, float level) {
  emu::TextureRead r{emu::Shape::D2, emu::Detail::Level, {x, y}};
  r.level = level;
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex2DLod(cudaTextureObject_t texObject, float x, float y, float level) {
  T ret;
  tex2DLod(&ret, texObject, x, y, level);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex2DLod(T* ptr, cudaTextureObject_t obj, float x, float y, float level, bool* isResident) {
  emu::TextureRead r{emu::Shape::D2, emu::Detail::Level, {x, y}};
  r.level = level;
  emu::take_texel(ptr, obj, r, isResident);
}
template <class T>
static __device__ T tex2DLod(cudaTextureObject_t texObject, float x, float y, float level, bool* isResident) {
  T ret;
  tex2DLod(&ret, texObject, x, y, level, isResident);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex3DLod(T* ptr, cudaTextureObject_t obj, float x, float y, float z, float level) {
  emu::TextureRead r{emu::Shape::D3, emu::Detail::Level, {x, y, z}};
  r.level = level;
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex3DLod(cudaTextureObject_t texObject, float x, float y, float z, float level) {
  T ret;
  tex3DLod(&ret, texObject, x, y, z, level);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex3DLod(T* ptr, cudaTextureObject_t obj, float x, float y, float z, float level, bool* isResident) {
  emu::TextureRead r{emu::Shape::D3, emu::Detail::Level, {x, y, z}};
  r.level = level;
  emu::take_texel(ptr, obj, r, isResident);
}
template <class T>
static __device__ T tex3DLod(cudaTextureObject_t texObject, float x, float y, float z, float level, bool* isResident) {
  T ret;
  tex3DLod(&ret, texObject, x, y, z, level, isResident);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex1DLayeredLod(T* ptr, cudaTextureObject_t obj, float x, int layer, float level) {
  emu::TextureRead r{emu::Shape::Layered1, emu::Detail::Level, {x}};
  r.layer = layer;
  r.level = level;
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex1DLayeredLod(cudaTextureObject_t texObject, float x, int layer, float level) {
  T ret;
  tex1DLayeredLod(&ret, texObject, x, layer, level);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex2DLayeredLod(T* ptr, cudaTextureObject_t obj, float x, float y, int layer, float level) {
  emu::TextureRead r{emu::Shape::Layered2, emu::Detail::Level, {x, y}};
  r.layer = layer;
  r.level = level;
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex2DLayeredLod(cudaTextureObject_t texObject, float x, float y, int layer, float level) {
  T ret;
  tex2DLayeredLod(&ret, texObject, x, y, layer, level);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex2DLayeredLod(T* ptr, cudaTextureObject_t obj, float x, float y, int layer, float level, bool* isResident) {
  emu::TextureRead r{emu::Shape::Layered2, emu::Detail::Level, {x, y}};
  r.layer = layer;
  r.level = level;
  emu::take_texel(ptr, obj, r, isResident);
}
template <class T>
static __device__ T tex2DLayeredLod(cudaTextureObject_t texObject, float x, float y, int layer, float level, bool* isResident) {
  T ret;
  tex2DLayeredLod(&ret, texObject, x, y, layer, level, isResident);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex1DGrad(T* ptr, cudaTextureObject_t obj, float x, float dPdx, float dPdy) {
  emu::TextureRead r{emu::Shape::D1, emu::Detail::Gradient, {x}};
  emu::derivative(r.dx, dPdx);
  emu::derivative(r.dy, dPdy);
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex1DGrad(cudaTextureObject_t texObject, float x, float dPdx, float dPdy) {
  T ret;
  tex1DGrad(&ret, texObject, x, dPdx, dPdy);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex2DGrad(T* ptr, cudaTextureObject_t obj, float x, float y, float2 dPdx, float2 dPdy) {
  emu::TextureRead r{emu::Shape::D2, emu::Detail::Gradient, {x, y}};
  emu::derivative(r.dx, dPdx);
  emu::derivative(r.dy, dPdy);
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex2DGrad(cudaTextureObject_t texObject, float x, float y, float2 dPdx, float2 dPdy) {
  T ret;
  tex2DGrad(&ret, texObject, x, y, dPdx, dPdy);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex2DGrad(T* ptr, cudaTextureObject_t obj, float x, float y, float2 dPdx, float2 dPdy, bool* isResident) {
  emu::TextureRead r{emu::Shape::D2, emu::Detail::Gradient, {x, y}};
  emu::derivative(r.dx, dPdx);
  emu::derivative(r.dy, dPdy);
  emu::take_texel(ptr, obj, r, isResident);
}
template <class T>
static __device__ T tex2DGrad(cudaTextureObject_t texObject, float x, float y, float2 dPdx, float2 dPdy, bool* isResident) {
  T ret;
  tex2DGrad(&ret, texObject, x, y, dPdx, dPdy, isResident);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex1DLayeredGrad(T* ptr, cudaTextureObject_t obj, float x, int layer, float dPdx, float dPdy) {
  emu::TextureRead r{emu::Shape::Layered1, emu::Detail::Gradient, {x}};
  r.layer = layer;
  emu::derivative(r.dx, dPdx);
  emu::derivative(r.dy, dPdy);
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex1DLayeredGrad(cudaTextureObject_t texObject, float x, int layer, float dPdx, float dPdy) {
  T ret;
  tex1DLayeredGrad(&ret, texObject, x, layer, dPdx, dPdy);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex2DLayeredGrad(T* ptr, cudaTextureObject_t obj, float x, float y, int layer, float2 dPdx, float2 dPdy) {
  emu::TextureRead r{emu::Shape::Layered2, emu::Detail::Gradient, {x, y}};
  r.layer = layer;
  emu::derivative(r.dx, dPdx);
  emu::derivative(r.dy, dPdy);
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex2DLayeredGrad(cudaTextureObject_t texObject, float x, float y, int layer, float2 dPdx, float2 dPdy) {
  T ret;
  tex2DLayeredGrad(&ret, texObject, x, y, layer, dPdx, dPdy);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex2DLayeredGrad(T* ptr, cudaTextureObject_t obj, float x, float y, int layer, float2 dPdx, float2 dPdy, bool* isResident) {
  emu::TextureRead r{emu::Shape::Layered2, emu::Detail::Gradient, {x, y}};
  r.layer = layer;
  emu::derivative(r.dx, dPdx);
  emu::derivative(r.dy, dPdy);
  emu::take_texel(ptr, obj, r, isResident);
}
template <class T>
static __device__ T tex2DLayeredGrad(cudaTextureObject_t texObject, float x, float y, int layer, float2 dPdx, float2 dPdy, bool* isResident) {
  T ret;
  tex2DLayeredGrad(&ret, texObject, x, y, layer, dPdx, dPdy, isResident);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type texCubemap(T* ptr, cudaTextureObject_t obj, float x, float y, float z) {
  emu::TextureRead r{emu::Shape::Cube, emu::Detail::Base, {x, y, z}};
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T texCubemap(cudaTextureObject_t texObject, float x, float y, float z) {
  T ret;
  texCubemap(&ret, texObject, x, y, z);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type texCubemapLayered(T* ptr, cudaTextureObject_t obj, float x, float y, float z, int layer) {
  emu::TextureRead r{emu::Shape::LayeredCube, emu::Detail::Base, {x, y, z}};
  r.layer = layer;
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T texCubemapLayered(cudaTextureObject_t texObject, float x, float y, float z, int layer) {
  T ret;
  texCubemapLayered(&ret, texObject, x, y, z, layer);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type texCubemapLod(T* ptr, cudaTextureObject_t obj, float x, float y, float z, float level) {
  emu::TextureRead r{emu::Shape::Cube, emu::Detail::Level, {x, y, z}};
  r.level = level;
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T texCubemapLod(cudaTextureObject_t texObject, float x, float y, float z, float level) {
  T ret;
  texCubemapLod(&ret, texObject, x, y, z, level);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type texCubemapLayeredLod(T* ptr, cudaTextureObject_t obj, float x, float y, float z, int layer, float level) {
  emu::TextureRead r{emu::Shape::LayeredCube, emu::Detail::Level, {x, y, z}};
  r.layer = layer;
  r.level = level;
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T texCubemapLayeredLod(cudaTextureObject_t texObject, float x, float y, float z, int layer, float level) {
  T ret;
  texCubemapLayeredLod(&ret, texObject, x, y, z, layer, level);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex3DGrad(T* ptr, cudaTextureObject_t obj, float x, float y, float z, float4 dPdx, float4 dPdy) {
  emu::TextureRead r{emu::Shape::D3, emu::Detail::Gradient, {x, y, z}};
  emu::derivative(r.dx, dPdx);
  emu::derivative(r.dy, dPdy);
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex3DGrad(cudaTextureObject_t texObject, float x, float y, float z, float4 dPdx, float4 dPdy) {
  T ret;
  tex3DGrad(&ret, texObject, x, y, z, dPdx, dPdy);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex3DGrad(T* ptr, cudaTextureObject_t obj, float x, float y, float z, float4 dPdx, float4 dPdy, bool* isResident) {
  emu::TextureRead r{emu::Shape::D3, emu::Detail::Gradient, {x, y, z}};
  emu::derivative(r.dx, dPdx);
  emu::derivative(r.dy, dPdy);
  emu::take_texel(ptr, obj, r, isResident);
}
template <class T>
static __device__ T tex3DGrad(cudaTextureObject_t texObject, float x, float y, float z, float4 dPdx, float4 dPdy, bool* isResident) {
  T ret;
  tex3DGrad(&ret, texObject, x, y, z, dPdx, dPdy, isResident);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type texCubemapGrad(T* ptr, cudaTextureObject_t obj, float x, float y, float z, float4 dPdx, float4 dPdy) {
  emu::TextureRead r{emu::Shape::Cube, emu::Detail::Gradient, {x, y, z}};
  emu::derivative(r.dx, dPdx);
  emu::derivative(r.dy, dPdy);
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T texCubemapGrad(cudaTextureObject_t texObject, float x, float y, float z, float4 dPdx, float4 dPdy) {
  T ret;
  texCubemapGrad(&ret, texObject, x, y, z, dPdx, dPdy);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type texCubemapLayeredGrad(T* ptr, cudaTextureObject_t obj, float x, float y, float z, int layer, float4 dPdx, float4 dPdy) {
  emu::TextureRead r{emu::Shape::LayeredCube, emu::Detail::Gradient, {x, y, z}};
  r.layer = layer;
  emu::derivative(r.dx, dPdx);
  emu::derivative(r.dy, dPdy);
  if (emu::cube_layers_grad_takes_dpdx_y<T>::value) r.dy[2] = dPdx.y; // as nvcc 13.5 builds it, see the trait
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T texCubemapLayeredGrad(cudaTextureObject_t texObject, float x, float y, float z, int layer, float4 dPdx, float4 dPdy) {
  T ret;
  texCubemapLayeredGrad(&ret, texObject, x, y, z, layer, dPdx, dPdy);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex2Dgather(T* ptr, cudaTextureObject_t obj, float x, float y, int comp = 0) {
  emu::TextureRead r{emu::Shape::Gather, emu::Detail::Base, {x, y}};
  r.layer = comp;
  emu::take_texel(ptr, obj, r);
}
template <class T>
static __device__ T tex2Dgather(cudaTextureObject_t to, float x, float y, int comp = 0) {
  T ret;
  tex2Dgather(&ret, to, x, y, comp);
  return ret;
}

template <typename T>
static __device__ typename __nv_itex_trait<T>::type tex2Dgather(T* ptr, cudaTextureObject_t obj, float x, float y, bool* isResident, int comp = 0) {
  emu::TextureRead r{emu::Shape::Gather, emu::Detail::Base, {x, y}};
  r.layer = comp;
  emu::take_texel(ptr, obj, r, isResident);
}
template <class T>
static __device__ T tex2Dgather(cudaTextureObject_t to, float x, float y, bool* isResident, int comp = 0) {
  T ret;
  tex2Dgather(&ret, to, x, y, isResident, comp);
  return ret;
}

#endif
#endif
