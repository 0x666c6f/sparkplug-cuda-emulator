// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "details/operations.h"
#include "details/atomic_update.h"

namespace cooperative_groups {
namespace details {
// CUDA's reduction dispatch checks the type parameter of a unary class
// template even if the callable's result would otherwise be compatible.
template <class T, class F>
inline constexpr bool reduction_argument = true;
template <class T, template <class> class Op, class U>
inline constexpr bool reduction_argument<T, Op<U>> = std::is_same_v<plain<T>, plain<U>>;
}  // namespace details

template <class G, class T, class F>
auto reduce(const G& group, T&& value, F&& op) -> decltype(op(value, value)) {
  using V = details::plain<T>;
  constexpr bool sparse = std::is_same_v<G, coalesced_group>;
  static_assert(details::supports_op<G>, "group reduction requires a single-warp tile or a coalesced group");
  static_assert(details::reduction_argument<T, std::remove_reference_t<F>>,
                "group reduction operator template argument must match the input type");
  static_assert(std::is_invocable_v<F&, V&, V>, "group reduction operator must accept a shuffled temporary");
  if constexpr (!details::value_result<T, decltype(op(value, value)), !sparse>()) {
    details::refuse_reference();
  } else {
    // The grouping and argument order affect rounding, signed zero ties
    // and NaN selection. Short coalesced groups broadcast the last prefix.
    if constexpr (sparse) {
      if (group.size() != 32) {
        auto aggregate = details::prefix(group, value, op);
        return group.shfl(aggregate, group.size() - 1);
      }
    }
    auto result = value;
    for (unsigned distance = group.size() / 2; distance; distance /= 2)
      result = op(result, group.shfl(result, group.thread_rank() ^ distance));
    return result;
  }
}

// CUDA's reduce_store_async through a plain pointer: the group reduces as
// above, then its rank-0 thread stores the result. The store completes
// before the call returns; CUDA only promises it after the group syncs.
template <class G, class D, class T, class F>
void reduce_store_async(const G& group, D* dst, T&& value, F&& op) {
  static_assert(std::is_same_v<std::remove_cv_t<D>, details::plain<T>>, "Destination and input types differ");
  auto result = reduce(group, static_cast<T&&>(value), op);
  if (group.thread_rank() == 0) *dst = result;
}
}  // namespace cooperative_groups
