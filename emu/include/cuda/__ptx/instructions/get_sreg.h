// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/__ptx/instructions/get_sreg.h> in libcu++, which reads lane special registers
// with inline PTX and exposes nothing to a host compiler. Provides lane-index special registers
// for <cuda/__warp/lane_mask.h> when compiling device code on the CPU emulator.
#ifndef CUDA_EMU_CCCL_PTX_GET_SREG_H
#define CUDA_EMU_CCCL_PTX_GET_SREG_H

#if !__has_include_next(<cuda/__ptx/instructions/get_sreg.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include_next <cuda/__ptx/instructions/get_sreg.h>

#if defined(CUDA_EMU_ENABLE_LIBCUDACXX_WARP) && !_CCCL_CUDA_COMPILATION()

#include "cuda_emu.h"
#include_next <cuda/std/cstdint>
#include_next <cuda/std/__cccl/prologue.h>

namespace emu {
namespace cccl_warp {
inline uint32_t lane() {
  running_lane();
  return B.cur->tid.x % 32u;
}
}  // namespace cccl_warp
}  // namespace emu

_CCCL_BEGIN_NAMESPACE_CUDA_PTX

template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint32_t get_sreg_laneid() { return ::emu::cccl_warp::lane(); }
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint32_t get_sreg_lanemask_eq() { return 1u << ::emu::cccl_warp::lane(); }
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint32_t get_sreg_lanemask_lt() { return (1u << ::emu::cccl_warp::lane()) - 1u; }
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint32_t get_sreg_lanemask_le() { return (2u << ::emu::cccl_warp::lane()) - 1u; }
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint32_t get_sreg_lanemask_ge() { return ~((1u << ::emu::cccl_warp::lane()) - 1u); }
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint32_t get_sreg_lanemask_gt() { return ~((2u << ::emu::cccl_warp::lane()) - 1u); }

_CCCL_END_NAMESPACE_CUDA_PTX

#include_next <cuda/std/__cccl/epilogue.h>

#endif  // !_CCCL_CUDA_COMPILATION()

#endif
