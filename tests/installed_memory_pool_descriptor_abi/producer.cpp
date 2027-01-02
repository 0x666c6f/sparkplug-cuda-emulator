// SPDX-License-Identifier: Apache-2.0
#include "descriptor.h"

#include <cstdio>

namespace memory_pool_descriptor_fixture {
namespace {

bool write_bytes(const char* path, const void* data, std::size_t size) {
  std::FILE* file = std::fopen(path, "wb");
  if (!file) return false;
  const bool written = std::fwrite(data, 1, size, file) == size;
  const bool closed = std::fclose(file) == 0;
  return written && closed;
}

}  // namespace

bool write_descriptors(const char* access_path, const char* pool_path) {
  const cudaMemAccessDesc access = populated_access();
  const cudaMemPoolProps pool = populated_pool();
  return write_bytes(access_path, &access, sizeof access) &&
         write_bytes(pool_path, &pool, sizeof pool);
}

}  // namespace memory_pool_descriptor_fixture
