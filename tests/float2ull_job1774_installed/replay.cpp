#include <ptx_inline.h>

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  const std::string_view fault = argc == 3 ? std::string_view(argv[2]) : "";
  if (argc == 3 && fault != "--infinity-substitution" &&
      fault != "--round-up-substitution" && fault != "--nearest-even-substitution") return 2;

  constexpr std::uint32_t positive_signaling_nan = 0x7f800001;
  constexpr std::uint32_t positive_infinity = 0x7f800000;
  constexpr std::uint32_t one_and_a_half = 0x3fc00000;
  constexpr std::array encodings{positive_signaling_nan, positive_infinity, one_and_a_half};
  std::ifstream input(argv[1]);
  std::array<unsigned, 2> differences{};
  for (const auto encoding : encodings) {
    std::uint32_t raw;
    std::array<std::uint64_t, 2> expected{};
    if (!(input >> std::hex >> raw >> expected[0] >> expected[1]) || raw != encoding)
      return 2;

    using emu::rounding::rn;
    using emu::rounding::ru;
    using emu::rounding::rd;
    const auto plain = emu::ptx::convert<std::uint64_t, float, rd, false, false>(raw);
    auto flushed = emu::ptx::convert<std::uint64_t, float, rd, true, false>(raw);
    if (fault == "--infinity-substitution" && raw == positive_signaling_nan)
      flushed = emu::ptx::convert<std::uint64_t, float, rd, true, false>(positive_infinity);
    if (fault == "--round-up-substitution" && raw == one_and_a_half)
      flushed = emu::ptx::convert<std::uint64_t, float, ru, true, false>(raw);
    if (fault == "--nearest-even-substitution" && raw == one_and_a_half)
      flushed = emu::ptx::convert<std::uint64_t, float, rn, true, false>(raw);

    const std::array actual{plain, flushed};
    for (std::size_t setting = 0; setting < actual.size(); ++setting) {
      if (actual[setting] == expected[setting]) continue;
      ++differences[setting];
      std::cout << "input " << std::hex << raw << " setting " << setting
                << " got " << actual[setting] << ", expected " << expected[setting] << '\n';
    }
  }
  input >> std::ws;
  if (!input.eof()) return 2;
  if (!fault.empty()) std::cout << fault.substr(2) << ' ';
  std::cout << "differences plain " << differences[0] << "/3, ftz " << differences[1] << "/3\n";
  return differences[0] || differences[1] ? 1 : 0;
}
