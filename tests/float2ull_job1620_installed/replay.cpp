#include <ptx_inline.h>

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  const bool zero_substitution = argc == 3 && std::string_view(argv[2]) == "--zero-substitution";
  if (argc == 3 && !zero_substitution) return 2;

  std::ifstream input(argv[1]);
  if (!input) return 2;

  constexpr std::array<std::uint32_t, 3> encodings{0x7fc00000, 0x7f800001, 0xffc00000};
  constexpr std::uint64_t nan_word = 0x8000000000000000ull;
  std::array<unsigned, 2> differences{};
  for (const auto encoding : encodings) {
    std::uint32_t raw;
    std::array<std::uint64_t, 2> expected{};
    if (!(input >> std::hex >> raw >> expected[0] >> expected[1]) ||
        raw != encoding || expected[0] != nan_word || expected[1] != nan_word) return 2;

    using emu::rounding::rn;
    const auto plain = emu::ptx::convert<std::uint64_t, float, rn, false, false>(raw);
    const auto ftz = emu::ptx::convert<std::uint64_t, float, rn, true, false>(raw);
    const std::array<std::uint64_t, 2> actual{plain, zero_substitution ? 0 : ftz};
    for (std::size_t setting = 0; setting < actual.size(); ++setting) {
      if (actual[setting] == expected[setting]) continue;
      ++differences[setting];
      std::cout << "input " << std::hex << raw << " setting " << setting
                << " got " << actual[setting] << ", expected " << expected[setting] << '\n';
    }
  }
  input >> std::ws;
  if (!input.eof()) return 2;
  std::cout << "differences plain " << differences[0] << "/3, ftz " << differences[1] << "/3\n";
  return differences[0] || differences[1] ? 1 : 0;
}
