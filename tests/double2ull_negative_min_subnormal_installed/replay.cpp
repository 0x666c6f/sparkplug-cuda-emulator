#include <rounding.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

// Replays __double2ull_{rd,ru,rn,rz} of the smallest negative FP64 subnormal against words.tsv (retained GB10 rounding
// columns), at full 64-bit width: the unsigned lower end saturates to 0 in every mode.
// Control: --signed converts with __double2ll_* instead. Its words must equal the direct GB10 rd and ru pair in signed.tsv
// (main double2ll_job1172_installed), and differ from the unsigned words in rd only (round-down gives -1).
// Prints every differing word; returns 2 if the conversion under test disagrees, 1 if the control differs (as it must).
static bool read_bits(std::ifstream& in, std::string& label, std::uint64_t& raw) {
  return bool(in >> label >> std::hex >> raw);
}

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) return 2;
  const bool signed_source = argc == 4 && std::string_view(argv[3]) == "--signed";
  if (argc == 4 && !signed_source) return 2;
  std::ifstream input(argv[1]), direct(argv[2]);
  if (!input || !direct) return 2;

  std::string label, direct_label;
  std::uint64_t raw, direct_raw;
  constexpr std::array modes{"rd", "ru", "rn", "rz"};
  std::array<std::uint64_t, modes.size()> reference{};
  std::array<std::uint64_t, 2> signed_reference{};
  if (!read_bits(input, label, raw)) return 2;
  for (auto& word : reference)
    if (!(input >> word)) return 2;
  if (!read_bits(direct, direct_label, direct_raw) || direct_raw != raw) return 2;
  for (auto& word : signed_reference)
    if (!(direct >> word)) return 2;
  input >> std::ws;
  direct >> std::ws;
  if (!input.eof() || !direct.eof()) return 2;

  double value;
  static_assert(sizeof(value) == sizeof(raw));
  std::memcpy(&value, &raw, sizeof(value));
  const std::array<std::uint64_t, modes.size()> actual =
      signed_source ? std::array<std::uint64_t, modes.size()>{std::uint64_t(__double2ll_rd(value)),
                                                              std::uint64_t(__double2ll_ru(value)),
                                                              std::uint64_t(__double2ll_rn(value)),
                                                              std::uint64_t(__double2ll_rz(value))}
                    : std::array<std::uint64_t, modes.size()>{__double2ull_rd(value), __double2ull_ru(value),
                                                              __double2ull_rn(value), __double2ull_rz(value)};
  std::array<unsigned, modes.size()> differences{};
  unsigned total = 0;
  bool wrong = false;
  for (std::size_t mode = 0; mode < modes.size(); ++mode) {
    if (actual[mode] == reference[mode]) continue;
    if (!signed_source) {
      std::cerr << label << " input " << std::hex << raw << " mode " << modes[mode] << " got " << actual[mode]
                << ", expected " << reference[mode] << std::dec << '\n';
      wrong = true;
    }
    ++differences[mode];
    ++total;
  }
  std::cout << "differences rd " << differences[0] << "/1, ru " << differences[1] << "/1, rn " << differences[2]
            << "/1, rz " << differences[3] << "/1\n";
  if (signed_source) {
    const bool rd = actual[0] == signed_reference[0], ru = actual[1] == signed_reference[1];
    std::cout << "signed words equal to " << direct_label << ": rd " << (rd ? "yes" : "no") << ", ru "
              << (ru ? "yes" : "no") << '\n';
    if (!rd || !ru) return 2;
  }
  if (wrong) return 2;
  return total != 0 ? 1 : 0;
}
