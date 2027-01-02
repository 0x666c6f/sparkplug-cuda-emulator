#include "cases.h"
#include <cuda/warp>
#include <cuda/std/type_traits>
#include "cuda_builtins.h"
#include "api.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Mask = cuda::device::lane_mask;
static_assert(cuda::std::is_same_v<decltype(&Mask::all_active), Mask (*)() noexcept>,
              "CUDA 13.5 lane_mask::all_active() signature mismatch");

[[gnu::noinline]] static uint32_t helper_all_active(uint32_t branch_tag) {
  asm volatile("" : "+r"(branch_tag));
  return Mask::all_active().value();
}

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--host-call") == 0) {
    // Calling a device-only warp mask intrinsic on the host must fail closed.
    volatile uint32_t v = Mask::all_active().value();
    return v == 0u ? 0 : 1;
  }
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <output.bin|--host-call>\n", argv[0]);
    return 1;
  }

  emu::require_build();
  alignas(128) static unsigned char shared[8192];
  emu::shared_region(shared, sizeof shared);

  using namespace lane_mask_all_active_test;
  std::vector<uint32_t> out(kTotalWords, kInactiveSentinel);

  emu::run_grid(1, kNumThreads, 0, [&] {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid / kWarpSize;
    const uint32_t lane = tid % kWarpSize;
    const uint32_t bit = 1u << lane;
    const uint32_t mask = kWarpMasks[warp];
    const uint32_t comp = kFullMask ^ mask;
    const bool in_mask = (mask & bit) != 0u;

    __syncwarp(kFullMask);
    out[kDirectFull * kNumThreads + tid] = Mask::all_active().value();

    __syncwarp(kFullMask);
    out[kHelperFull * kNumThreads + tid] = helper_all_active(1u);

    __syncwarp(kFullMask);
    if (in_mask) {
      __syncwarp(mask);
      out[kDirectSparse * kNumThreads + tid] = Mask::all_active().value();
    }

    __syncwarp(kFullMask);
    if (in_mask) {
      __syncwarp(mask);
      out[kHelperSparse * kNumThreads + tid] = helper_all_active(2u);
    }

    __syncwarp(kFullMask);
    if (in_mask) {
      __syncwarp(mask);
      out[kDirectSplit * kNumThreads + tid] = Mask::all_active().value();
    } else {
      __syncwarp(comp);
      out[kDirectSplit * kNumThreads + tid] = Mask::all_active().value();
    }

    __syncwarp(kFullMask);
#ifdef PROBE_WRONG_GROUP
    const uint32_t tag = in_mask ? 3u : 4u;
    __syncwarp(kFullMask);
    out[kHelperSplit * kNumThreads + tid] = helper_all_active(tag);
#else
    if (in_mask) {
      __syncwarp(mask);
      out[kHelperSplit * kNumThreads + tid] = helper_all_active(3u);
    } else {
      __syncwarp(comp);
      out[kHelperSplit * kNumThreads + tid] = helper_all_active(4u);
    }
#endif
  });

  FILE* f = std::fopen(argv[1], "wb");
  if (!f) {
    std::perror("fopen");
    return 2;
  }
  if (std::fwrite(out.data(), sizeof(uint32_t), out.size(), f) != out.size()) {
    std::perror("fwrite");
    std::fclose(f);
    return 3;
  }
  std::fclose(f);
  return 0;
}
