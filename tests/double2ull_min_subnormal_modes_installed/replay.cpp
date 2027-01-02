#include <rounding.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

// Replays __double2ull_{rd,ru,rn,rz} of the smallest positive FP64 subnormal against words.tsv (retained GB10 rounding
// columns), at full 64-bit width.
// Controls: --ru-for-rz converts the rz word with __double2ull_ru (a wrong rounding direction); --flushed-operand converts
// +0 in place of the subnormal input (an operand flush to zero).
// Prints every differing word; returns 2 if the conversion under test disagrees, 1 if a control differs (as it must).
int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  const std::string_view control = argc == 3 ? argv[2] : "";
  const bool ru_for_rz = control == "--ru-for-rz", flushed = control == "--flushed-operand";
  if (argc == 3 && !ru_for_rz && !flushed) return 2;
  std::ifstream input(argv[1]);
  if (!input) return 2;

  constexpr std::array modes{"rd", "ru", "rn", "rz"};
  std::array<unsigned, modes.size()> differences{};
  unsigned rows = 0, total = 0;
  bool wrong = false;
  std::string source;
  while (input >> source) {
    std::uint64_t raw;
    std::array<std::uint64_t, modes.size()> reference{};
    if (!(input >> std::hex >> raw)) return 2;
    for (auto& word : reference)
      if (!(input >> word)) return 2;
    ++rows;

    double value;
    static_assert(sizeof(value) == sizeof(raw));
    const std::uint64_t operand = flushed ? 0 : raw;
    std::memcpy(&value, &operand, sizeof(value));
    const std::array<std::uint64_t, modes.size()> actual{
        __double2ull_rd(value), __double2ull_ru(value), __double2ull_rn(value),
        ru_for_rz ? __double2ull_ru(value) : __double2ull_rz(value)};
    for (std::size_t mode = 0; mode < modes.size(); ++mode) {
      if (actual[mode] == reference[mode]) continue;
      if (control.empty()) {
        std::cerr << source << " input " << std::hex << raw << " mode " << modes[mode] << " got " << actual[mode]
                  << ", expected " << reference[mode] << std::dec << '\n';
        wrong = true;
      }
      ++differences[mode];
      ++total;
    }
  }
  if (!input.eof() || rows == 0) return 2;
  std::cout << "differences rd " << differences[0] << '/' << rows << ", ru " << differences[1] << '/' << rows << ", rn "
            << differences[2] << '/' << rows << ", rz " << differences[3] << '/' << rows << '\n';
  if (wrong) return 2;
  return total != 0 ? 1 : 0;
}
