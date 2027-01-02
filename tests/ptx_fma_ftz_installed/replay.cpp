#include <cstdint>
#include <cstdio>
#include "ptx_traps.h"

float fused_ftz(float x, float y, float z) {
  float answer;
  asm volatile("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(answer) : "f"(x), "f"(y), "f"(z));
  return answer;
}

float fused(float x, float y, float z) {
  float answer;
  asm volatile("fma.rn.f32 %0, %1, %2, %3;" : "=f"(answer) : "f"(x), "f"(y), "f"(z));
  return answer;
}

// The control: the product rounded and flushed on its own, then added.
float unfused_ftz(float x, float y, float z) {
  float product, answer;
  asm volatile("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(product) : "f"(x), "f"(y));
  asm volatile("add.rn.ftz.f32 %0, %1, %2;" : "=f"(answer) : "f"(product), "f"(z));
  return answer;
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  FILE* input = std::fopen(argv[1], "r");
  if (!input) return 2;
  unsigned x, y, z;
  int parsed = 0;
  while ((parsed = std::fscanf(input, "%x %x %x", &x, &y, &z)) == 3) {
    const auto a = emu::bits<float>(std::uint32_t(x));
    const auto b = emu::bits<float>(std::uint32_t(y));
    const auto c = emu::bits<float>(std::uint32_t(z));
    std::printf("%08x %08x %08x\n", emu::bits<std::uint32_t>(fused(a, b, c)),
                emu::bits<std::uint32_t>(fused_ftz(a, b, c)), emu::bits<std::uint32_t>(unfused_ftz(a, b, c)));
  }
  const bool valid = parsed == EOF && std::feof(input);
  return std::fclose(input) || !valid ? 2 : 0;
}
