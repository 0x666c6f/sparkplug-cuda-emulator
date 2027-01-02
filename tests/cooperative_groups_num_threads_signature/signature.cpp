// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <type_traits>

using Group = cooperative_groups::thread_group;
#ifdef CHECK_WRONG_RETURN_TYPE
using NumThreads = unsigned int (Group::*)() const;
#else
using NumThreads = unsigned long long (Group::*)() const;
#endif

static_assert(std::is_same_v<decltype(&Group::num_threads), NumThreads>,
              "thread_group::num_threads exact signature");
