// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cstdlib/aligned_alloc.h> in libcu++. In device code its aligned_alloc calls __cuda_syscall_aligned_malloc, which only the CUDA
// device runtime has; the emulator has none, so a kernel that calls it would not link. Here it takes memory of the host's heap, aligned as asked, which the
// device free of the emulator (the C library's free) gives back. As on a GB10: an alignment that is not a power of two, and memory that is not there, give nullptr.
#ifndef CUDA_EMU_CSTDLIB_ALIGNED_ALLOC_H
#define CUDA_EMU_CSTDLIB_ALIGNED_ALLOC_H

#if !__has_include_next(<cuda/std/__cstdlib/aligned_alloc.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include_next <cuda/std/__cstdlib/aligned_alloc.h>

#if _CCCL_CUDA_COMPILATION()
#include <stdlib.h>
extern "C" inline void* __cuda_syscall_aligned_malloc(size_t nbytes, size_t align) {
  if (align == 0 || (align & (align - 1)) != 0) return nullptr;
  void* p = nullptr;
  return ::posix_memalign(&p, align < sizeof(void*) ? sizeof(void*) : align, nbytes ? nbytes : 1) == 0 ? p : nullptr;
}
#endif

#endif
