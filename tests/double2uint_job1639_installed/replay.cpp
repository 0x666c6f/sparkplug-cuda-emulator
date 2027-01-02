#include <rounding.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  const std::string_view control = argc == 3 ? argv[2] : "";
  const bool signed_conversion = control == "--signed-conversion";
  const bool zero_nan = control == "--zero-nan";
  if (argc == 3 && !signed_conversion && !zero_nan) return 2;
  std::ifstream input(argv[1]);
  if (!input) return 2;

  constexpr std::array modes{"rd", "ru", "rn", "rz"};
  std::array<unsigned, modes.size()> differences{};
  unsigned total = 0;
  for (unsigned row = 0; row < 7; ++row) {
    std::string source;
    std::uint64_t raw;
    std::array<std::uint32_t, modes.size()> unsigned_reference{}, signed_reference{};
    if (!(input >> source >> std::hex >> raw)) return 2;
    for (auto& word : unsigned_reference)
      if (!(input >> word)) return 2;
    for (auto& word : signed_reference)
      if (!(input >> word)) return 2;

    double value;
    static_assert(sizeof(value) == sizeof(raw));
    std::memcpy(&value, &raw, sizeof(value));
    auto actual = signed_conversion
        ? std::array{static_cast<std::uint32_t>(__double2int_rd(value)),
                     static_cast<std::uint32_t>(__double2int_ru(value)),
                     static_cast<std::uint32_t>(__double2int_rn(value)),
                     static_cast<std::uint32_t>(__double2int_rz(value))}
        : std::array<std::uint32_t, modes.size()>{__double2uint_rd(value), __double2uint_ru(value),
                                                  __double2uint_rn(value), __double2uint_rz(value)};
    const bool substitute = zero_nan && (raw & 0x7fffffffffffffffull) > 0x7ff0000000000000ull;
    if (substitute) actual.fill(0);
    auto expected = signed_conversion ? signed_reference : unsigned_reference;
    if (substitute) expected.fill(0);
    for (std::size_t mode = 0; mode < modes.size(); ++mode) {
      if (actual[mode] != expected[mode]) {
        std::cerr << source << " input " << std::hex << raw << " mode " << modes[mode]
                  << " got " << actual[mode] << ", expected " << expected[mode] << '\n';
        return 2;
      }
      differences[mode] += actual[mode] != unsigned_reference[mode];
      total += actual[mode] != unsigned_reference[mode];
    }
  }
  input >> std::ws;
  if (!input.eof()) return 2;
  std::cout << "differences rd " << differences[0] << "/7, ru " << differences[1]
            << "/7, rn " << differences[2] << "/7, rz " << differences[3] << "/7\n";
  return total != 0 ? 1 : 0;
}
