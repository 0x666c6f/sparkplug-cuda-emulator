// SPDX-License-Identifier: Apache-2.0
// stacksave, stackrestore and alloca of inline PTX (PTX ISA 9.5, 9.7.19), with the stack pointer of PTX itself: one for
// each lane, over the lowest bytes of the lane's own stack, so that the memory is local memory of the lane.
//   alloca: ptr = (sp - size) rounded down to max(align, 8); sp = ptr. stacksave: sp. stackrestore: sp = a.
// The memory stays until the lane ends or a stackrestore gives it back. A GB10 also gives it back when a PTX function
// returns; which C++ functions nvcc keeps as PTX functions is not known here. tests/ptx_stack has the rules of a GB10
// (gpuq gate 2804).
#ifndef CUDA_EMU_PTX_STACK_H
#define CUDA_EMU_PTX_STACK_H

#include <stdint.h>

#include <map>
#include <tuple>

#include "cuda_emu.h"

namespace emu::ptx::stack {

// cudaLimitStackSize of a GB10 by default. The emulator does not read a limit that a program sets.
constexpr uintptr_t kLimit = 1024;

struct Lane {
  uintptr_t top, sp;
};
/* The stack of the running lane: 1024 bytes below a multiple of 1024 in the lowest 2048 of its own stack, which the
 * C++ of the lane reaches only when its stack is full anyway. New for each lane of each launch. */
inline Lane& lane() {
  running_lane();
  using Key = std::tuple<uint64_t, uint32_t, uint32_t, uint32_t, uint32_t>;
  static thread_local std::map<Key, Lane> all;
  static thread_local uint64_t grid = 0;
  const uint64_t g = grid_id();
  if (g != grid) all.clear(), grid = g;
  const uintptr_t bottom = uintptr_t(B.cur->stack.get());
  auto [it, fresh] = all.try_emplace(Key{g, B.idx.x, B.idx.y, B.idx.z, thread_number(*B.cur)});
  if (fresh) {
    const uintptr_t top = (bottom + 2 * kLimit) / kLimit * kLimit;
    it->second = Lane{top, top};
  }
  if (it->second.top - kLimit < bottom) stop("alloca: no stack of PTX for this lane");
  return it->second;
}
[[noreturn]] inline void too_much() {
  stop("alloca of more bytes, or a larger alignment, than the 1024 bytes of stack of a thread: a GB10 ends the kernel with error 700 when the memory is used");
}
inline uint64_t allocate(uint64_t bytes, uint64_t align) {
  Lane& l = lane();
  if (align > kLimit || bytes > kLimit || l.sp - (l.top - kLimit) < bytes) too_much();
  const uintptr_t p = (l.sp - bytes) & ~uintptr_t(align - 1);
  if (p < l.top - kLimit) too_much();
  return l.sp = p;
}
inline uint64_t save() { return lane().sp; }
inline void restore(uint64_t value, bool narrow) {
  Lane& l = lane();
  const uintptr_t a = narrow ? uintptr_t(from_local(uint32_t(value))) : uintptr_t(value);
  if (a < l.top - kLimit || a > l.top) stop("stackrestore of a value that no stacksave of this lane gave: PTX leaves it undefined");
  l.sp = a;
}

}  // namespace emu::ptx::stack

#endif
