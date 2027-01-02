// SPDX-License-Identifier: Apache-2.0
// The matrices of a warp in fragments, and products of them: what include/mma.h and ptx_wmma.h share. It has no name of CUDA's FP16 headers. tests/wmma/README.md has the evidence.
#ifndef CUDA_EMU_WMMA_TILE_H
#define CUDA_EMU_WMMA_TILE_H

#include "mma_sync.h"

namespace emu {
namespace wmma {

using mma::Form;
using mma::Type;

// A matrix that a warp has in fragments. A and B have `lines`, rows of A or columns of B, with K elements each.
struct Tile {
  char use;
  int m, n, k;
  Type type;
  constexpr int bits() const { return Form().bits(type); }
  constexpr int lines() const { return use == 'a' ? m : n; }
  constexpr bool three() const { return k == 16 && ((m == 16 && n == 16) || (m == 32 && n == 8) || (m == 8 && n == 32)); }
  // How many elements a lane has, or 0 for a fragment that CUDA does not have. `rows` is -1 without a layout.
  constexpr int elements(int rows) const {
    if (use == 'c') {
      const bool has = three() ? type == Type::f16 || type == Type::f32 || type == Type::s32 : m == 16 && n == 16 && k == 8 ? type == Type::f32
                       : m == 8 && n == 8 && (k == 4 ? type == Type::f64 : (k == 32 || k == 128) && type == Type::s32);
      return has && rows < 0 ? m * n / 32 : 0;
    }
    if (rows < 0) return 0;
    switch (type) {
      case Type::f16: return three() ? 16 : 0;  // twice or four times the same where the matrix has less for a lane
      case Type::bf16: case Type::u8: case Type::s8: return three() ? lines() * k / 32 : 0;
      case Type::tf32: return m == 16 && n == 16 && k == 8 ? 4 : 0;
      case Type::f64: return m == 8 && n == 8 && k == 4 ? 1 : 0;
      case Type::u4: case Type::s4: return m == 8 && n == 8 && k == 32 && rows == (use == 'a') ? 8 : 0;
      case Type::b1: return m == 8 && n == 8 && k == 128 && rows == (use == 'a') ? 32 : 0;
      default: return 0;
    }
  }
  // And in how many words of storage.
  constexpr int stored(int rows) const { return bits() < 8 && use != 'c' ? elements(rows) * bits() / 32 : elements(rows); }
};
// Which element of the matrix a GB10 has as element i of the fragment of lane 4g + t.
struct Place {
  int row, column;
};
constexpr Place place(const Tile& tile, int lane, int i) {
  const int g = lane / 4, t = lane % 4;
  if (tile.use == 'c') {
    const int low = i % 2, high = i / 2;
    if (tile.m == 8 && tile.n == 8) return {g, 2 * t + i};
    if (tile.m == 32) return {g + 8 * high, 2 * t + low};
    if (tile.n == 32) return {2 * t + low, g + 8 * high};
    return {g + 8 * (high % 2), 2 * t + low + 8 * (high / 2)};
  }
  // Registers of `each` elements go through K in steps of four lanes. A tall tile has lines g and g + 8 in turn, then two more. The other has one after the other.
  const int each = tile.bits() == 64 ? 1 : 32 / tile.bits(), steps = tile.k / (4 * each), all = tile.lines(), word = i / each % (steps * (all / 8));
  const bool tall = all == 32 || (tile.use == 'a' && all == 16);
  const int line = g + (tall ? 8 * (word % 2) + 16 * (word / (2 * steps)) : 8 * (word / steps)), step = tall ? word / 2 % steps : word % steps;
  const int along = each * (4 * step + t) + i % each;
  return tile.use == 'a' ? Place{line, along} : Place{along, line};
}

// Which addresses a GB10 takes, and in which steps of bytes it counts a stride. CUDA asks for addresses on 32 bytes and strides in steps of 16, and its own samples do not
// keep to that. A stride between two steps is cut short without a word, or stops where `cut` is false. tests/wmma/addresses.cu has the measurement.
struct Steps {
  int address, stride;
  bool cut;
};
constexpr Steps steps(const Tile& tile, bool rows) {
  const int size = tile.bits() / 8;
  if (tile.use == 'c') {
    const int pair = rows == (tile.n != 32) ? 2 * size : size;  // the two neighbours of a lane are side by side in memory, or not
    return size == 2 ? Steps{4, 4, true} : size == 8 ? Steps{pair, pair, false} : Steps{pair, pair, true};
  }
  if (size == 1) return rows == (tile.use == 'a') ? Steps{4, 4, false} : Steps{1, 1, false};
  return size == 8 ? Steps{8, 8, false} : Steps{4, 4, true};
}

// The warp agrees on the original arguments before any lane touches memory.
unsigned meet_memory(const void* p, unsigned ldm, const Tile& tile, bool rows, bool store, bool allow_cut);

inline size_t memory_index(Place at, unsigned ldm, unsigned rounded, const Tile& tile, bool rows) {
  const size_t line = rows ? at.row : at.column;
  const size_t slot = rows ? at.column : at.row;
  // The next eight-line group starts at the unrounded stride, except for 16x16 accumulators.
  const size_t group = tile.use == 'c' && tile.m == 16 && tile.n == 16 ? 0 : line / 8 * 8;
  return group * ldm + (line - group) * rounded + slot;
}

inline int lane() { return int(lane_number()); }
// Each lane reads and writes its own elements here, in the caller's code, where a race check sees them.
template <bool AllowCut = false, class Storage, class Memory>
inline void load(Storage* x, int storage, const Memory* p, unsigned ldm, const Tile& tile, bool rows) {
  const unsigned rounded = meet_memory(p, ldm, tile, rows, false, AllowCut);
  const int l = lane(), packed = 8 * int(sizeof(Storage)) / tile.bits();
  for (int i = 0; i < storage; i++) {
    const Place at = place(tile, l, i * packed);
    x[i] = reinterpret_cast<const Storage*>(p)[memory_index(at, ldm, rounded, tile, rows) / size_t(packed)];
  }
}
template <bool AllowCut = false, class T>
inline void store(T* p, const T* x, int count, unsigned ldm, const Tile& tile, bool rows) {
  const unsigned rounded = meet_memory(p, ldm, tile, rows, true, AllowCut);
  const int l = lane();
  for (int i = 0; i < count; i++) {
    const Place at = place(tile, l, i);
    p[memory_index(at, ldm, rounded, tile, rows)] = x[i];
  }
}

// D = A B + C by the instructions that nvcc makes of it for a GB10. A shape of 16 x 16 or 32 x 8 is two of 16 x 8, and 8 x 32 is that with rows and columns in each
// other's place. An FP16 C under an FP32 D is widened, and an FP16 D over an FP32 C is rounded once more. tf32 takes K in two steps of four.
constexpr Form form(const Tile& a, Type sum, int k, bool saturate, bool exclusive) {
  Form f;
  f.refused = nullptr;
  f.m = uint16_t(a.m * a.n == 64 ? 8 : 16);
  f.n = 8;
  f.k = uint16_t(k);
  f.a = f.b = a.type;
  f.d = f.c = sum;
  f.saturate = saturate;
  f.exclusive = exclusive;
  return f;
}
template <Type SUM, class D, class A, class C>
inline void product(D* d, const A* a, const A* b, const C* c, const Tile& tile, bool saturate = false, bool exclusive = false, Form::Round round = Form::rn) {
  const int k = tile.type == Type::tf32 ? 4 : tile.k;
  Form f = form(tile, SUM, k, saturate, exclusive);
  f.round = round;
  const bool flipped = tile.n == 32, square = tile.m == 16;
  const uint32_t *tall = reinterpret_cast<const uint32_t*>(flipped ? b : a), *flat = reinterpret_cast<const uint32_t*>(flipped ? a : b);
  for (int half = 0; half < tile.m * tile.n / (8 * f.m); half++) {
    const uint32_t *x = tall + (square ? 0 : half * f.a_words()), *y = flat + (square ? half * f.b_words() * (tile.k / k) : 0);
    const int each = f.m * f.n / 32;  // elements of C and D
    alignas(8) uint32_t sum[8] = {}, *const words = sum;
    if constexpr (SUM == Type::f32 && sizeof(C) == 2) for (int i = 0; i < each; i++) {
      uint16_t narrow;
      memcpy(&narrow, c + each * half + i, 2);
      sum[i] = bits<uint32_t>(float_of_half(narrow));
    }
    else memcpy(sum, c + each * half, size_t(each) * sizeof(C));
    for (int step = 0; step < tile.k / k; step++) mma::sync(f, words, x + step * f.a_words(), y + step * f.b_words(), words);
    if constexpr (SUM == Type::f32 && sizeof(D) == 2) for (int i = 0; i < each; i++) {
      const uint16_t narrow = half_rn(bits<float>(sum[i]));
      memcpy(d + each * half + i, &narrow, 2);
    }
    else memcpy(d + each * half, sum, size_t(each) * sizeof(D));
  }
}

}  // namespace wmma
}  // namespace emu

#endif
