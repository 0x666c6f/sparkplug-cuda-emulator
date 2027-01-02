// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <driver_types.h>

#include <cstddef>
#include <cstdint>

namespace memory_pool_descriptor_fixture {

inline void* patterned_security_attributes() {
  return reinterpret_cast<void*>(
      static_cast<std::uintptr_t>(0x1122334455667788ULL));
}

inline bool reserved_matches(const unsigned char* values, std::size_t size) {
  for (std::size_t i = 0; i < size; ++i) {
    if (values[i] != static_cast<unsigned char>(i + 1)) return false;
  }
  return true;
}

inline cudaMemAccessDesc populated_access() {
  cudaMemAccessDesc value{};
  value.location.type = cudaMemLocationTypeDeviceLocalityDomain;
  value.location.localized.deviceId = 0x11;
  value.location.localized.localityDomainId = 0x22;
  value.flags = static_cast<cudaMemAccessFlags>(0x5);
  return value;
}

inline cudaMemPoolProps populated_pool() {
  cudaMemPoolProps value{};
  value.allocType = static_cast<cudaMemAllocationType>(0x2);
  value.handleTypes = static_cast<cudaMemAllocationHandleType>(0x8);
  value.location.type = cudaMemLocationTypeDeviceLocalityDomain;
  value.location.localized.deviceId = 0x33;
  value.location.localized.localityDomainId = 0x44;
  value.win32SecurityAttributes = patterned_security_attributes();
  value.maxSize = static_cast<size_t>(0x0102030405060708ULL);
  value.usage = 0x0909;
  for (std::size_t i = 0; i < sizeof value.reserved; ++i) {
    value.reserved[i] = static_cast<unsigned char>(i + 1);
  }
  value.reserved1 = 0x7f;
  return value;
}

inline bool matches(const cudaMemAccessDesc& value) {
  return value.location.type == cudaMemLocationTypeDeviceLocalityDomain &&
         value.location.id == 0x2211 &&
         value.location.localized.deviceId == 0x11 &&
         value.location.localized.localityDomainId == 0x22 &&
         value.flags == static_cast<cudaMemAccessFlags>(0x5);
}

inline bool matches(const cudaMemPoolProps& value) {
  return value.allocType == static_cast<cudaMemAllocationType>(0x2) &&
         value.handleTypes == static_cast<cudaMemAllocationHandleType>(0x8) &&
         value.location.type == cudaMemLocationTypeDeviceLocalityDomain &&
         value.location.id == 0x4433 &&
         value.location.localized.deviceId == 0x33 &&
         value.location.localized.localityDomainId == 0x44 &&
         value.win32SecurityAttributes == patterned_security_attributes() &&
         value.maxSize == static_cast<size_t>(0x0102030405060708ULL) &&
         value.usage == 0x0909 &&
         reserved_matches(value.reserved, sizeof value.reserved) &&
         value.reserved1 == 0x7f;
}

bool write_descriptors(const char* access_path, const char* pool_path);

}  // namespace memory_pool_descriptor_fixture
