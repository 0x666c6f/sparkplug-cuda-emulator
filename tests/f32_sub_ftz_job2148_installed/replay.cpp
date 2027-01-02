#include <cstdint>
#include <cstdio>
#include "ptx_traps.h"

float subtract(float left, float right) {
  float answer;
  asm volatile("sub.rn.f32 %0, %1, %2;" : "=f"(answer) : "f"(left), "f"(right));
  return answer;
}

float subtract_ftz(float left, float right) {
  float answer;
  asm volatile("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(answer) : "f"(left), "f"(right));
  return answer;
}

float flush_subnormal(float value) {
  const auto word = emu::bits<std::uint32_t>(value);
  return (word & 0x7f800000u) ? value : emu::bits<float>(word & 0x80000000u);
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  FILE* input = std::fopen(argv[1], "r");
  if (!input) return 2;
  unsigned left, right;
  int parsed = 0;
  while ((parsed = std::fscanf(input, "%x %x", &left, &right)) == 2) {
    const auto a = emu::bits<float>(std::uint32_t(left));
    const auto b = emu::bits<float>(std::uint32_t(right));
    const float plain = subtract(a, b);
    const auto ftz = emu::bits<std::uint32_t>(subtract_ftz(a, b));
    const float missing_operand_flush = flush_subnormal(plain);
    const float missing_result_flush = subtract(flush_subnormal(a), flush_subnormal(b));
    const auto lost_zero_sign = ftz == 0x80000000u ? 0u : ftz;
    std::printf("%08x %08x %08x %08x %08x %08x %08x\n", left, right,
                emu::bits<std::uint32_t>(plain), ftz,
                emu::bits<std::uint32_t>(missing_operand_flush),
                emu::bits<std::uint32_t>(missing_result_flush), lost_zero_sign);
  }
  const bool valid = parsed == EOF && std::feof(input);
  return std::fclose(input) || !valid ? 2 : 0;
}
