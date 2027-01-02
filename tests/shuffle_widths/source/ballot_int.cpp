// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_ENABLE_BALLOT_INT
#include "ballot.h"
#include <type_traits>
static_assert(std::is_same_v<decltype(&__ballot_sync), uint32_t (*)(uint32_t, int)>);
void with_int(uint32_t* out) { sparse_ballot(out); }
