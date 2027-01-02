#pragma once

#include <cstdint>

namespace lane_mask_all_active_test {

constexpr uint32_t kNumWarps = 8;
constexpr uint32_t kWarpSize = 32;
constexpr uint32_t kNumThreads = kNumWarps * kWarpSize;  // 256
constexpr uint32_t kNumCases = 6;
constexpr uint32_t kTotalWords = kNumCases * kNumThreads;  // 1536
constexpr uint32_t kFullMask = 0xffffffffu;
constexpr uint32_t kInactiveSentinel = 0x00000000u;

constexpr uint32_t kWarpMasks[kNumWarps] = {
    0xffffffffu,  // warp 0: full warp (32 lanes)
    0x00000001u,  // warp 1: lane 0 only (1 lane)
    0x80000000u,  // warp 2: lane 31 only (1 lane)
    0x55555555u,  // warp 3: even lanes (16 lanes)
    0xaaaaaaaau,  // warp 4: odd lanes (16 lanes)
    0x22222222u,  // warp 5: lane % 4 == 1 (8 lanes)
    0x84000009u,  // warp 6: irregular sparse {0, 3, 26, 31} (4 lanes)
    0x00ffff00u,  // warp 7: middle contiguous {8..23} (16 lanes)
};

enum CaseIndex : uint32_t {
  kDirectFull = 0,
  kHelperFull = 1,
  kDirectSparse = 2,
  kHelperSparse = 3,
  kDirectSplit = 4,
  kHelperSplit = 5,
};

}  // namespace lane_mask_all_active_test
