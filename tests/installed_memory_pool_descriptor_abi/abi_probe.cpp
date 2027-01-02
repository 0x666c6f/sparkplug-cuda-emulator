// SPDX-License-Identifier: Apache-2.0
// Print the host ABI of memory-pool descriptors from CUDA or the emulator.
#include <driver_types.h>

#include <cstddef>
#include <cstdio>

int main() {
  std::printf("host pointer_size=%zu size_t_size=%zu int_size=%zu uint_size=%zu ushort_size=%zu uchar_size=%zu location_type_size=%zu access_flags_size=%zu allocation_type_size=%zu handle_type_size=%zu\n",
              sizeof(void*), sizeof(size_t), sizeof(int), sizeof(unsigned int),
              sizeof(unsigned short), sizeof(unsigned char),
              sizeof(enum cudaMemLocationType), sizeof(enum cudaMemAccessFlags),
              sizeof(enum cudaMemAllocationType), sizeof(enum cudaMemAllocationHandleType));
  std::printf("cudaMemLocation size=%zu align=%zu type=%zu id=%zu deviceId=%zu localityDomainId=%zu type_size=%zu id_size=%zu deviceId_size=%zu localityDomainId_size=%zu\n",
              sizeof(cudaMemLocation), alignof(cudaMemLocation),
              offsetof(cudaMemLocation, type), offsetof(cudaMemLocation, id),
              offsetof(cudaMemLocation, localized.deviceId),
              offsetof(cudaMemLocation, localized.localityDomainId),
              sizeof(((cudaMemLocation*)0)->type), sizeof(((cudaMemLocation*)0)->id),
              sizeof(((cudaMemLocation*)0)->localized.deviceId),
              sizeof(((cudaMemLocation*)0)->localized.localityDomainId));
  std::printf("cudaMemAccessDesc size=%zu align=%zu location=%zu flags=%zu location_size=%zu flags_size=%zu location_align=%zu\n",
              sizeof(cudaMemAccessDesc), alignof(cudaMemAccessDesc),
              offsetof(cudaMemAccessDesc, location), offsetof(cudaMemAccessDesc, flags),
              sizeof(((cudaMemAccessDesc*)0)->location),
              sizeof(((cudaMemAccessDesc*)0)->flags), alignof(cudaMemLocation));
  std::printf("cudaMemPoolProps size=%zu align=%zu allocType=%zu handleTypes=%zu location=%zu win32SecurityAttributes=%zu maxSize=%zu usage=%zu reserved=%zu reserved1=%zu allocType_size=%zu handleTypes_size=%zu location_size=%zu pointer_size=%zu maxSize_size=%zu usage_size=%zu reserved_size=%zu reserved1_size=%zu location_align=%zu\n",
              sizeof(cudaMemPoolProps), alignof(cudaMemPoolProps),
              offsetof(cudaMemPoolProps, allocType),
              offsetof(cudaMemPoolProps, handleTypes),
              offsetof(cudaMemPoolProps, location),
              offsetof(cudaMemPoolProps, win32SecurityAttributes),
              offsetof(cudaMemPoolProps, maxSize), offsetof(cudaMemPoolProps, usage),
              offsetof(cudaMemPoolProps, reserved), offsetof(cudaMemPoolProps, reserved1),
              sizeof(((cudaMemPoolProps*)0)->allocType),
              sizeof(((cudaMemPoolProps*)0)->handleTypes),
              sizeof(((cudaMemPoolProps*)0)->location),
              sizeof(((cudaMemPoolProps*)0)->win32SecurityAttributes),
              sizeof(((cudaMemPoolProps*)0)->maxSize),
              sizeof(((cudaMemPoolProps*)0)->usage),
              sizeof(((cudaMemPoolProps*)0)->reserved),
              sizeof(((cudaMemPoolProps*)0)->reserved1), alignof(cudaMemLocation));
  return std::ferror(stdout) ? 1 : 0;
}
