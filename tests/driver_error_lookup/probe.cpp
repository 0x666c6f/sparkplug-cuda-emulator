// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <initializer_list>

static constexpr char sentinel[] = "unchanged";

static void report(int value) {
  const char* name = sentinel;
  const char* description = sentinel;
  const auto name_status = cuGetErrorName(static_cast<CUresult>(value), &name);
  const auto desc_status = cuGetErrorString(static_cast<CUresult>(value), &description);
  std::printf("%d | %d | %s | %d | %s\n", value, name_status,
              name ? name : "<null>", desc_status, description ? description : "<null>");
}

int main() {
  const int declared[] = {
#include "codes.inc"
  };
  for (int value : declared) report(value);
  for (int value : {9, 33, 99, 199, 404, 819, 920, 998, 1000}) report(value);
}
