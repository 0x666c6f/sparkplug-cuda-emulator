#include <cstdint>
#include <cstdio>
#include "ptx_traps.h"

float divide(float x, float y) {
  float answer;
  asm volatile("div.rn.f32 %0, %1, %2;" : "=f"(answer) : "f"(x), "f"(y));
  return answer;
}

float divide_ftz(float x, float y) {
  float answer;
  asm volatile("div.rn.ftz.f32 %0, %1, %2;" : "=f"(answer) : "f"(x), "f"(y));
  return answer;
}

std::uint32_t word(float value) { return emu::bits<std::uint32_t>(value); }

float flush(float value) {
  const auto w = word(value);
  return (w & 0x7f800000u) ? value : emu::bits<float>(w & 0x80000000u);
}

// Prints the operands, div.rn.f32, div.rn.ftz.f32 and four controls: operand flush omitted (plain
// quotient, then flushed), result flush omitted (flushed operands, plain quotient), flush decided after
// the rounding (flushed operands, plain quotient, then flushed) and the sign of a zero discarded.
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  FILE* input = std::fopen(argv[1], "r");
  if (!input) return 2;
  unsigned x, y;
  int parsed = 0;
  while ((parsed = std::fscanf(input, "%x %x", &x, &y)) == 2) {
    const auto a = emu::bits<float>(std::uint32_t(x)), b = emu::bits<float>(std::uint32_t(y));
    const auto ftz = word(divide_ftz(a, b));
    std::printf("%08x %08x %08x %08x %08x %08x %08x %08x\n", x, y, word(divide(a, b)), ftz,
                word(flush(divide(a, b))), word(divide(flush(a), flush(b))),
                word(flush(divide(flush(a), flush(b)))), ftz == 0x80000000u ? 0u : ftz);
  }
  const bool valid = parsed == EOF && std::feof(input);
  return std::fclose(input) || !valid ? 2 : 0;
}
