// SPDX-License-Identifier: Apache-2.0
// reduce_update_async and reduce_store_async into cuda::atomic<T, Scope> and const cuda::atomic_ref<T, Scope>&.
// The destination is any type with a value_type and libcu++'s atomic members, so that this header does not need libcu++.
#pragma once

#include "operations.h"

namespace cooperative_groups {
template <class G, class T, class F>
auto reduce(const G& group, T&& value, F&& op) -> decltype(op(value, value));

namespace details {
template <class D, class = void>
inline constexpr bool atomic_destination = false;
template <class D>
inline constexpr bool atomic_destination<D, std::void_t<typename D::value_type, decltype(std::declval<D&>().load())>> = true;

// CUDA 13.5 takes one native atomic for these operators on integers of 4 or 8 bytes, and a compare-exchange loop otherwise.
enum class atomic_form { exchange, add, min, max, conjunction, disjunction, difference };
template <class F>
inline constexpr atomic_form atomic_form_of = atomic_form::exchange;
template <class U>
inline constexpr atomic_form atomic_form_of<plus<U>> = atomic_form::add;
template <class U>
inline constexpr atomic_form atomic_form_of<less<U>> = atomic_form::min;
template <class U>
inline constexpr atomic_form atomic_form_of<greater<U>> = atomic_form::max;
template <class U>
inline constexpr atomic_form atomic_form_of<bit_and<U>> = atomic_form::conjunction;
template <class U>
inline constexpr atomic_form atomic_form_of<bit_or<U>> = atomic_form::disjunction;
template <class U>
inline constexpr atomic_form atomic_form_of<bit_xor<U>> = atomic_form::difference;

// A value-initialized memory order is memory_order_relaxed, the order CUDA uses for all of these.
template <class V, class F, class D>
V atomic_update(D& dst, V value, F& op) {
  constexpr atomic_form form =
      std::is_integral_v<V> && (sizeof(V) == 4 || sizeof(V) == 8) ? atomic_form_of<std::remove_cv_t<F>> : atomic_form::exchange;
  if constexpr (form == atomic_form::add) return dst.fetch_add(value, {});
  else if constexpr (form == atomic_form::min) return dst.fetch_min(value, {});
  else if constexpr (form == atomic_form::max) return dst.fetch_max(value, {});
  else if constexpr (form == atomic_form::conjunction) return dst.fetch_and(value, {});
  else if constexpr (form == atomic_form::disjunction) return dst.fetch_or(value, {});
  else if constexpr (form == atomic_form::difference) return dst.fetch_xor(value, {});
  else {
    V old = dst.load({});
    while (!dst.compare_exchange_weak(old, op(old, value), {})) {
    }
    return old;
  }
}

template <class D, class T>
using atomic_target = std::enable_if_t<atomic_destination<std::remove_cv_t<std::remove_reference_t<D>>>,
                                       std::remove_cv_t<std::remove_reference_t<D>>>;
}  // namespace details

// The group reduces, and its thread of rank 0 applies the result to the destination with one relaxed atomic operation.
template <class G, class D, class T, class F, class A = details::atomic_target<D, T>>
void reduce_update_async(const G& group, D&& dst, T&& value, F&& op) {
  static_assert(std::is_same_v<std::remove_cv_t<typename A::value_type>, details::plain<T>>, "Destination and input types differ");
  auto result = reduce(group, static_cast<T&&>(value), op);
  if (group.thread_rank() == 0) details::atomic_update(dst, result, op);
}

template <class G, class D, class T, class F, class A = details::atomic_target<D, T>>
void reduce_store_async(const G& group, D&& dst, T&& value, F&& op) {
  static_assert(std::is_same_v<std::remove_cv_t<typename A::value_type>, details::plain<T>>, "Destination and input types differ");
  auto result = reduce(group, static_cast<T&&>(value), op);
  if (group.thread_rank() == 0) dst.store(result, {});
}
}  // namespace cooperative_groups
