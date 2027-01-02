// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "details/atomic_update.h"
#include "details/operations.h"

namespace cooperative_groups {
template <class G, class T, class F>
auto inclusive_scan(const G& group, T&& value, F&& op) -> decltype(op(value, value)) {
  if constexpr (!details::supports_op<G>) {
    static_assert(details::supports_op<G>, "group scan requires a single-warp tile or a coalesced group");
  } else if constexpr (details::value_result<T, decltype(op(value, value))>()) {
    return details::prefix(group, value, op);
  } else {
    details::refuse_reference();
  }
}
template <class G, class T>
details::plain<T> inclusive_scan(const G& group, T&& value) {
  return inclusive_scan(group, std::forward<T>(value), plus<details::plain<T>>{});
}
template <class G, class T, class F>
auto exclusive_scan(const G& group, T&& value, F&& op) -> decltype(op(value, value)) {
  if constexpr (!details::supports_op<G>) {
    static_assert(details::supports_op<G>, "group scan requires a single-warp tile or a coalesced group");
  } else if constexpr (details::value_result<T, decltype(op(value, value))>()) {
    auto current = details::prefix(group, value, op);
    auto previous = group.shfl_up(current, 1);
    return group.thread_rank() ? previous : details::plain<T>{};
  } else {
    details::refuse_reference();
  }
}
template <class G, class T>
details::plain<T> exclusive_scan(const G& group, T&& value) {
  return exclusive_scan(group, std::forward<T>(value), plus<details::plain<T>>{});
}

// Scans into cuda::atomic<T, Scope>& and const cuda::atomic_ref<T, Scope>&, as CUDA 13.5 does them for coalesced groups
// and single-warp tiles: the group scans, its last thread applies the total to the destination with one relaxed atomic
// operation (details/atomic_update.h), every thread receives the old value and returns op(old, its own scan result).
namespace details {
template <bool Exclusive, class G, class D, class T, class F>
auto scan_update(const G& group, D& dst, T&& value, F&& op) -> decltype(op(value, value)) {
  using A = std::remove_cv_t<std::remove_reference_t<D>>;
  static_assert(supports_op<G>, "group scan_update requires a single-warp tile or a coalesced group");
  static_assert(std::is_same_v<std::remove_cv_t<typename A::value_type>, plain<T>>, "Destination and input types differ");
  if constexpr (!value_result<T, decltype(op(value, value))>()) {
    refuse_reference();
  } else {
    auto result = prefix(group, value, op);
    plain<T> old{};
    if (group.thread_rank() == group.size() - 1) old = atomic_update(dst, result, op);
    old = group.shfl(old, group.size() - 1);
    if constexpr (Exclusive) {
      const auto previous = group.shfl_up(result, 1);
      result = group.thread_rank() ? previous : plain<T>{};
    }
    return op(old, result);
  }
}
}  // namespace details

template <class G, class D, class T, class F, class A = details::atomic_target<D, T>>
auto inclusive_scan_update(const G& group, D&& dst, T&& value, F&& op) -> decltype(op(value, value)) {
  return details::scan_update<false>(group, dst, static_cast<T&&>(value), op);
}
template <class G, class D, class T, class A = details::atomic_target<D, T>>
std::remove_cv_t<typename A::value_type> inclusive_scan_update(const G& group, D&& dst, T&& value) {
  return details::scan_update<false>(group, dst, static_cast<T&&>(value), plus<std::remove_cv_t<typename A::value_type>>{});
}
template <class G, class D, class T, class F, class A = details::atomic_target<D, T>>
auto exclusive_scan_update(const G& group, D&& dst, T&& value, F&& op) -> decltype(op(value, value)) {
  return details::scan_update<true>(group, dst, static_cast<T&&>(value), op);
}
template <class G, class D, class T, class A = details::atomic_target<D, T>>
std::remove_cv_t<typename A::value_type> exclusive_scan_update(const G& group, D&& dst, T&& value) {
  return details::scan_update<true>(group, dst, static_cast<T&&>(value), plus<std::remove_cv_t<typename A::value_type>>{});
}
}  // namespace cooperative_groups
