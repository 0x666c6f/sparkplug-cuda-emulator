/* shared_region.cpp — registers the emulator's 4 KiB shared-memory guard buffer before main()
 * so unchanged CUDA programs (here probe.cu, as nvcc ran it on the GB10) can launch kernels with zero source edits.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#define CUDA_EMU_NO_KERNEL
#include "cuda_emu.h"

namespace {
alignas(16) uint8_t g_default_shared_guard[4096];

__attribute__((constructor)) void init_emulator_shared_region() {
  emu::shared_region(g_default_shared_guard, sizeof(g_default_shared_guard));
}
}  // namespace
