// SPDX-License-Identifier: Apache-2.0
// In place of the toolkit's mma.h: the warp matrix functions of the CUDA C++ Programming Guide, 5.4.11, with the fragments and the bits of a GB10
// (tests/wmma/README.md). Outside API 1. What CUDA leaves undefined stops: docs/CUDA_SCOPE.md.
#ifndef CUDA_EMU_MMA_H
#define CUDA_EMU_MMA_H

#include <type_traits>

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "../wmma_tile.h"

namespace nvcuda {
namespace wmma {

struct row_major;
struct col_major;
struct matrix_a;
struct matrix_b;
struct accumulator;
enum layout_t { mem_row_major, mem_col_major };

namespace precision {
struct tf32;
}
namespace experimental {
namespace precision {
struct u4;
struct s4;
struct b1;
}
enum bmmaBitOp { bmmaBitOpXOR = 1, bmmaBitOpAND = 2 };
enum bmmaAccumulateOp { bmmaAccumulateOpPOPC = 1 };
}

// How a fragment stores its elements, and what fill_fragment takes for one.
template <typename T>
struct helper_traits {
  typedef T element_type, storage_element_type, fill_argument_type;
};
template <>
struct helper_traits<precision::tf32> {
  typedef precision::tf32 element_type;
  typedef float storage_element_type, fill_argument_type;
};
template <>
struct helper_traits<experimental::precision::u4> {
  typedef experimental::precision::u4 element_type;
  typedef unsigned int storage_element_type, fill_argument_type;
};
template <>
struct helper_traits<experimental::precision::s4> {
  typedef experimental::precision::s4 element_type;
  typedef int storage_element_type, fill_argument_type;
};
template <>
struct helper_traits<experimental::precision::b1> {
  typedef experimental::precision::b1 element_type;
  typedef unsigned int storage_element_type, fill_argument_type;
};

}  // namespace wmma
}  // namespace nvcuda

namespace emu {
namespace wmma {

using mma::Form;
using mma::Type;

// The element types: what each is to the instructions, and how it stands in memory.
template <class T> struct Of { static constexpr Type type = Type::none; typedef T Memory; };
template <> struct Of<__half> { static constexpr Type type = Type::f16; typedef __half Memory; };
template <> struct Of<__nv_bfloat16> { static constexpr Type type = Type::bf16; typedef __nv_bfloat16 Memory; };
template <> struct Of<nvcuda::wmma::precision::tf32> { static constexpr Type type = Type::tf32; typedef float Memory; };
template <> struct Of<float> { static constexpr Type type = Type::f32; typedef float Memory; };
template <> struct Of<double> { static constexpr Type type = Type::f64; typedef double Memory; };
template <> struct Of<int> { static constexpr Type type = Type::s32; typedef int Memory; };
template <> struct Of<signed char> { static constexpr Type type = Type::s8; typedef signed char Memory; };
template <> struct Of<unsigned char> { static constexpr Type type = Type::u8; typedef unsigned char Memory; };
template <> struct Of<nvcuda::wmma::experimental::precision::u4> { static constexpr Type type = Type::u4; typedef void Memory; };
template <> struct Of<nvcuda::wmma::experimental::precision::s4> { static constexpr Type type = Type::s4; typedef void Memory; };
template <> struct Of<nvcuda::wmma::experimental::precision::b1> { static constexpr Type type = Type::b1; typedef void Memory; };
template <class Use> constexpr char kUse = 0;
template <> constexpr char kUse<nvcuda::wmma::matrix_a> = 'a';
template <> constexpr char kUse<nvcuda::wmma::matrix_b> = 'b';
template <> constexpr char kUse<nvcuda::wmma::accumulator> = 'c';
template <class Layout> constexpr int kRows = -1;
template <> constexpr int kRows<nvcuda::wmma::row_major> = 1;
template <> constexpr int kRows<nvcuda::wmma::col_major> = 0;

}  // namespace wmma
}  // namespace emu

namespace nvcuda {
namespace wmma {

template <typename T, int size, int packed_size = size>
struct alignas(8) __frag_base {
  enum { num_elements = size };
  enum { num_storage_elements = packed_size };
  typedef T element_type;
  typedef typename helper_traits<T>::storage_element_type storage_element_type;
  storage_element_type x[num_storage_elements];
};
template <typename Use, int m, int n, int k, typename T, typename Layout = void>
class fragment : public __frag_base<T, emu::wmma::Tile{emu::wmma::kUse<Use>, m, n, k, emu::wmma::Of<T>::type}.elements(emu::wmma::kRows<Layout>),
                                    emu::wmma::Tile{emu::wmma::kUse<Use>, m, n, k, emu::wmma::Of<T>::type}.stored(emu::wmma::kRows<Layout>)> {
  static_assert(emu::wmma::Tile{emu::wmma::kUse<Use>, m, n, k, emu::wmma::Of<T>::type}.elements(emu::wmma::kRows<Layout>) != 0, "CUDA has no such fragment");
};

// The arguments that all lanes of a warp share must be the same in all.
template <int m, int n, int k, typename T, typename Layout>
static inline void load_matrix_sync(fragment<matrix_a, m, n, k, T, Layout>& a, const typename emu::wmma::Of<T>::Memory* p, unsigned ldm) {
  emu::wmma::load<true>(a.x, a.num_storage_elements, p, ldm, {'a', m, n, k, emu::wmma::Of<T>::type}, emu::wmma::kRows<Layout> == 1);
}
template <int m, int n, int k, typename T, typename Layout>
static inline void load_matrix_sync(fragment<matrix_b, m, n, k, T, Layout>& b, const typename emu::wmma::Of<T>::Memory* p, unsigned ldm) {
  emu::wmma::load<true>(b.x, b.num_storage_elements, p, ldm, {'b', m, n, k, emu::wmma::Of<T>::type}, emu::wmma::kRows<Layout> == 1);
}
template <int m, int n, int k, typename T>
static inline void load_matrix_sync(fragment<accumulator, m, n, k, T>& c, const typename emu::wmma::Of<T>::Memory* p, unsigned ldm, layout_t layout) {
  emu::wmma::load<true>(c.x, c.num_storage_elements, p, ldm, {'c', m, n, k, emu::wmma::Of<T>::type}, layout == mem_row_major);
}
template <int m, int n, int k, typename T>
static inline void store_matrix_sync(typename emu::wmma::Of<T>::Memory* p, const fragment<accumulator, m, n, k, T>& d, unsigned ldm, layout_t layout) {
  emu::wmma::store<true>(p, d.x, d.num_elements, ldm, {'c', m, n, k, emu::wmma::Of<T>::type}, layout == mem_row_major);
}

template <typename T, int size, int packed_size>
static inline void fill_fragment(__frag_base<T, size, packed_size>& f, const typename helper_traits<T>::fill_argument_type& in) {
  typename helper_traits<T>::storage_element_type v = in;
  if constexpr (size != packed_size) {  // elements of 4 bits or one
    const unsigned low = unsigned(in) & (size == 32 ? 1u : 15u);
    v = decltype(v)(low * (size == 32 ? 0xFFFFFFFFu : 0x11111111u));
  }
  for (int i = 0; i < packed_size; i++) f.x[i] = v;
}

// FP16 with any two of FP16 and FP32 for D and C.
template <int m, int n, int k, typename D, typename LayoutA, typename LayoutB, typename C>
static inline void mma_sync(fragment<accumulator, m, n, k, D>& d, const fragment<matrix_a, m, n, k, __half, LayoutA>& a, const fragment<matrix_b, m, n, k, __half, LayoutB>& b,
                            const fragment<accumulator, m, n, k, C>& c) {
  using namespace emu::wmma;
  static_assert(sizeof(D) + sizeof(C) <= 8 && Of<D>::type != Type::s32 && Of<C>::type != Type::s32, "a product of FP16 has FP16 or FP32 accumulators");
  product<sizeof(D) + sizeof(C) == 4 ? Type::f16 : Type::f32>(d.x, a.x, b.x, c.x, {'a', m, n, k, Type::f16});
}
// BF16, tf32 and FP64.
template <int m, int n, int k, typename T, typename LayoutA, typename LayoutB, typename C>
static inline typename std::enable_if<emu::wmma::Of<T>::type != emu::wmma::Type::f16 && emu::wmma::Of<C>::type != emu::wmma::Type::s32>::type mma_sync(
    fragment<accumulator, m, n, k, C>& d, const fragment<matrix_a, m, n, k, T, LayoutA>& a, const fragment<matrix_b, m, n, k, T, LayoutB>& b, const fragment<accumulator, m, n, k, C>& c) {
  using namespace emu::wmma;
  static_assert(Of<C>::type == (Of<T>::type == Type::f64 ? Type::f64 : Type::f32), "CUDA has no such accumulator for this product");
  product<Of<C>::type>(d.x, a.x, b.x, c.x, {'a', m, n, k, Of<T>::type});
}
// Integers of 8 and 4 bits. With satf a sum past an int is its nearest end, without it the low 32 bits.
template <int m, int n, int k, typename T, typename LayoutA, typename LayoutB>
static inline typename std::enable_if<(emu::wmma::Of<T>::type >= emu::wmma::Type::u8 && emu::wmma::Of<T>::type <= emu::wmma::Type::s4)>::type mma_sync(
    fragment<accumulator, m, n, k, int>& d, const fragment<matrix_a, m, n, k, T, LayoutA>& a, const fragment<matrix_b, m, n, k, T, LayoutB>& b, const fragment<accumulator, m, n, k, int>& c,
    bool satf = false) {
  using namespace emu::wmma;
  product<Type::s32>(d.x, a.x, b.x, c.x, {'a', m, n, k, Of<T>::type}, satf);
}
static inline void bmma_sync(fragment<accumulator, 8, 8, 128, int>& d, const fragment<matrix_a, 8, 8, 128, experimental::precision::b1, row_major>& a,
                             const fragment<matrix_b, 8, 8, 128, experimental::precision::b1, col_major>& b, const fragment<accumulator, 8, 8, 128, int>& c,
                             experimental::bmmaBitOp op = experimental::bmmaBitOpXOR, experimental::bmmaAccumulateOp = experimental::bmmaAccumulateOpPOPC) {
  using namespace emu::wmma;
  product<Type::s32>(d.x, a.x, b.x, c.x, {'a', 8, 8, 128, Type::b1}, false, op == experimental::bmmaBitOpXOR);
}

// To nearest, and from the middle away from zero. A NaN loses its low bits, as on a GB10: one that has no others becomes an infinity.
static inline float __float_to_tf32(float in) {
  const uint32_t x = emu::bits<uint32_t>(in);
  return emu::bits<float>((x + ((x & 0x7FFFFFFFu) > 0x7F800000u ? 0u : 0x1000u)) & ~0x1FFFu);
}

}  // namespace wmma
}  // namespace nvcuda

#endif
