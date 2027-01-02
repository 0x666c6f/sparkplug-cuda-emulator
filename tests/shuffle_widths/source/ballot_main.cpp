// SPDX-License-Identifier: Apache-2.0
#include "cuda_builtins.h"
#include <array>
#include <cstdio>
#include <string_view>

void with_int(uint32_t* out);
void by_default(uint32_t* out);

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string_view mode = argv[1];
  if (mode != "int" && mode != "bool") return 2;
  const auto kernel = mode == "int" ? with_int : by_default;
  std::array<uint32_t, 3 * 10 * 128> out{};
  out.fill(0xdeadbeefu);
  alignas(128) static unsigned char shared[8192];
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(2, 64, 0, [&] { kernel(out.data()); });
  return std::fwrite(out.data(), sizeof(out[0]), out.size(), stdout) != out.size();
}
