#include <ptx_inline.h>

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

using namespace emu::rounding;

template <class Dest, bool Flush>
std::array<std::uint64_t, 4> convert_modes(std::uint32_t input) {
  return {
      static_cast<std::uint64_t>(emu::ptx::convert<Dest, float, rd, Flush, false>(input)),
      static_cast<std::uint64_t>(emu::ptx::convert<Dest, float, ru, Flush, false>(input)),
      static_cast<std::uint64_t>(emu::ptx::convert<Dest, float, rn, Flush, false>(input)),
      static_cast<std::uint64_t>(emu::ptx::convert<Dest, float, rz, Flush, false>(input)),
  };
}

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  const std::string_view control = argc == 3 ? argv[2] : "";
  const bool signed_conversion = control == "--signed-conversion";
  const bool omit_ftz = control == "--omit-ftz";
  if (argc == 3 && !signed_conversion && !omit_ftz) return 2;
  std::ifstream input(argv[1]);
  if (!input) return 2;

  std::array<unsigned, 2> differences{};
  for (unsigned row = 0; row < 10; ++row) {
    std::string source;
    std::uint32_t raw;
    std::array<std::array<std::uint64_t, 4>, 2> unsigned_words{}, signed_words{};
    if (!(input >> source >> std::hex >> raw)) return 2;
    for (auto& reference : {&unsigned_words, &signed_words})
      for (auto& setting : *reference)
        for (auto& word : setting)
          if (!(input >> word)) return 2;

    const auto plain = signed_conversion ? convert_modes<std::int64_t, false>(raw)
                                         : convert_modes<std::uint64_t, false>(raw);
    const auto flushed = signed_conversion ? convert_modes<std::int64_t, true>(raw)
                                           : omit_ftz ? plain : convert_modes<std::uint64_t, true>(raw);
    const std::array actual{plain, flushed};
    auto expected = signed_conversion ? signed_words : unsigned_words;
    if (omit_ftz) expected[1] = expected[0];
    for (std::size_t setting = 0; setting < actual.size(); ++setting) {
      for (std::size_t mode = 0; mode < plain.size(); ++mode) {
        if (actual[setting][mode] != expected[setting][mode]) {
          std::cerr << source << " input " << std::hex << raw << " setting " << setting
                    << " mode " << mode << " got " << actual[setting][mode]
                    << ", expected " << expected[setting][mode] << '\n';
          return 2;
        }
        differences[setting] += actual[setting][mode] != unsigned_words[setting][mode];
      }
    }
  }
  input >> std::ws;
  if (!input.eof()) return 2;
  std::cout << "differences plain " << differences[0] << "/40, ftz " << differences[1] << "/40\n";
  return differences[0] || differences[1] ? 1 : 0;
}
