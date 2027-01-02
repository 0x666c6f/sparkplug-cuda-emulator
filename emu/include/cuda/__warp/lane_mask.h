// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/__warp/lane_mask.h> in libcu++. Exposes cuda::device::lane_mask (including
// lane_mask::all_active()) to host C++ builds on the CPU emulator while remaining a transparent
// pass-through under real nvcc or an enclosing device overlay.
#ifndef CUDA_EMU_CCCL_WARP_LANE_MASK_H
#define CUDA_EMU_CCCL_WARP_LANE_MASK_H

#if !__has_include_next(<cuda/__warp/lane_mask.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include_next <cuda/std/detail/__config>

#if !defined(CUDA_EMU_ENABLE_LIBCUDACXX_WARP) || _CCCL_CUDA_COMPILATION()
#include_next <cuda/__warp/lane_mask.h>
#else

#include "cuda_emu.h"
#include <array>
#include <map>
#include <mutex>
#include <stdint.h>
#include <unwind.h>

#include_next <cuda/cmath>
#include_next <cuda/std/cstdint>
#include_next <cuda/std/cstring>
#include_next <cuda/std/memory>
#include_next <cuda/std/type_traits>
#include_next <cuda/type_traits>
#include <cuda/__ptx/instructions/get_sreg.h>

namespace emu {
namespace cccl_warp {
namespace detail {

constexpr size_t kMaxCallFrames = 8;
// The return addresses, then the site of the lane's last __syncwarp: two branches that end in the same call can share its return
// addresses when the host compiler merges them, but not the __syncwarp each lane passed last.
using CallChain = std::array<uintptr_t, kMaxCallFrames + 1>;

struct UnwindState {
  CallChain chain{};
  size_t count = 0;
  bool skip_first = true;
};

inline _Unwind_Reason_Code unwind_cb(_Unwind_Context* ctx, void* arg) {
  auto* st = static_cast<UnwindState*>(arg);
  if (st->skip_first) {
    st->skip_first = false;
    return _URC_NO_REASON;
  }
  if (st->count >= kMaxCallFrames) return _URC_END_OF_STACK;
  const uintptr_t ip = _Unwind_GetIP(ctx);
  if (ip == 0) return _URC_END_OF_STACK;
  st->chain[st->count++] = ip;
  return _URC_NO_REASON;
}

inline const void* intern_call_chain(const CallChain& chain) {
  static std::mutex mu;
  static std::map<CallChain, char> table;
  std::lock_guard<std::mutex> lock(mu);
  return &table[chain];
}

}  // namespace detail

__attribute__((noinline)) inline uint32_t active_lanes() {
  if (!emu::B.cur || emu::B.cur->state != emu::RUN) return emu::active_mask(nullptr);  // which stops, as __activemask outside a running lane
  detail::UnwindState st{};
  _Unwind_Backtrace(detail::unwind_cb, &st);
  st.chain[detail::kMaxCallFrames] = reinterpret_cast<uintptr_t>(emu::last_warp_sync_site());
  return emu::active_mask(detail::intern_call_chain(st.chain));
}

}  // namespace cccl_warp
}  // namespace emu

#pragma push_macro("_CCCL_CUDA_COMPILATION")
#pragma push_macro("__cccl_ptx_isa")
#pragma push_macro("NV_IF_TARGET")
#pragma push_macro("NV_IF_ELSE_TARGET")
#pragma push_macro("__activemask")
#undef _CCCL_CUDA_COMPILATION
#undef __cccl_ptx_isa
#undef NV_IF_TARGET
#undef NV_IF_ELSE_TARGET
#undef __activemask
#define _CCCL_CUDA_COMPILATION() 1
#define __cccl_ptx_isa 600ULL
#define CUDA_EMU_CCCL_BARE(...) __VA_ARGS__
#define NV_IF_TARGET(...)
#define NV_IF_ELSE_TARGET(condition, yes, no) CUDA_EMU_CCCL_BARE yes
#define __activemask emu::cccl_warp::active_lanes

#include_next <cuda/__warp/lane_mask.h>

#undef CUDA_EMU_CCCL_BARE
#pragma pop_macro("__activemask")
#pragma pop_macro("NV_IF_ELSE_TARGET")
#pragma pop_macro("NV_IF_TARGET")
#pragma pop_macro("__cccl_ptx_isa")
#pragma pop_macro("_CCCL_CUDA_COMPILATION")

#endif  // _CCCL_CUDA_COMPILATION()

#endif
