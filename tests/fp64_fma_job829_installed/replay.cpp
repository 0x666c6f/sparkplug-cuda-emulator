#include <rounding.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>

template <class To, class From>
To bits(From value) {
  static_assert(sizeof(To) == sizeof(From));
  To output;
  std::memcpy(&output, &value, sizeof(output));
  return output;
}

void emit(double value) {
  auto word = bits<std::uint64_t>(value);
  for (unsigned byte = 0; byte < sizeof(word); ++byte) {
    std::cout.put(static_cast<char>(word & 0xff));
    word >>= 8;
  }
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  using Fma = double (*)(double, double, double, cudaRoundMode);
  const Fma fused = static_cast<Fma>(&::fma);
  const std::array<cudaRoundMode, 4> modes{
      cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};
  std::ifstream input(argv[1]);
  if (!input) return 2;
  for (unsigned row = 0; row < 1472; ++row) {
    unsigned mode;
    std::uint64_t x, y, z;
    if (!(input >> std::dec >> mode >> std::hex >> x >> y >> z) || mode >= modes.size()) {
      return 2;
    }
    const double a = bits<double>(x), b = bits<double>(y), c = bits<double>(z);
    emit(fused(a, b, c, modes[mode]));
    emit(fused(a, b, c, modes[(mode + 1) % modes.size()]));
    emit(dadd(dmul(a, b, modes[mode]), c, modes[mode]));
  }
  input >> std::ws;
  return input.eof() && std::cout.flush() ? 0 : 2;
}
