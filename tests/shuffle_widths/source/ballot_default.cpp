// SPDX-License-Identifier: Apache-2.0
#include "ballot.h"
#include <type_traits>
static_assert(std::is_same_v<decltype(&__ballot_sync), uint32_t (*)(uint32_t, bool)>);
void by_default(uint32_t* out) { sparse_ballot(out); }
