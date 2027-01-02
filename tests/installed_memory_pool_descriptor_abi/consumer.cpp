// SPDX-License-Identifier: Apache-2.0
#include "descriptor.h"

#include <cstdio>

namespace memory_pool_descriptor_fixture {
namespace {

template <typename T>
bool read_bytes(const char* path, T& value) {
  std::FILE* file = std::fopen(path, "rb");
  if (!file) return false;
  const bool read = std::fread(&value, 1, sizeof value, file) == sizeof value;
  const bool extra = std::fgetc(file) != EOF;
  const bool closed = std::fclose(file) == 0;
  return read && !extra && closed;
}

}  // namespace

}  // namespace memory_pool_descriptor_fixture

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  if (!memory_pool_descriptor_fixture::write_descriptors(argv[1], argv[2])) return 3;

  cudaMemAccessDesc access{};
  cudaMemPoolProps pool{};
  const bool access_read =
      memory_pool_descriptor_fixture::read_bytes(argv[1], access);
  const bool pool_read = memory_pool_descriptor_fixture::read_bytes(argv[2], pool);
  if (!access_read || !pool_read) return 4;
  return memory_pool_descriptor_fixture::matches(access) &&
                 memory_pool_descriptor_fixture::matches(pool)
             ? 0
             : 1;
}
