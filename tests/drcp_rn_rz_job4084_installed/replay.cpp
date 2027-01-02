#include <rounding.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

template <class To, class From>
To bits(From value) {
  static_assert(sizeof(To) == sizeof(From));
  To output;
  std::memcpy(&output, &value, sizeof(output));
  return output;
}

bool read_word(std::istream& stream, std::uint64_t& word) {
  word = 0;
  for (unsigned i = 0; i < 8; ++i) {
    const auto byte = stream.get();
    if (byte == std::char_traits<char>::eof()) return false;
    word |= std::uint64_t{static_cast<unsigned char>(byte)} << (8 * i);
  }
  return true;
}

// Replays GB10 job 4084: __drcp_rn then __drcp_rz for each of the 195 inputs of job 905.
// With --toward-zero, __drcp_rz stands in for __drcp_rn and the nearest-even words must change.
int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) return 2;
  const std::string_view variant = argc == 4 ? argv[3] : "";
  if (argc == 4 && variant != "--toward-zero") return 2;
  const bool toward_zero = variant == "--toward-zero";
  const auto nearest = toward_zero ? __drcp_rz : __drcp_rn;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;
  std::size_t changed = 0;
  for (std::size_t row = 0; row < 195; ++row) {
    std::string label;
    std::uint64_t x, rn, rz;
    if (!(input >> label >> std::hex >> x >> rn >> rz)) return 2;
    std::uint64_t device_rn, device_rz;
    if (!read_word(golden, device_rn) || !read_word(golden, device_rz) ||
        rn != device_rn || rz != device_rz) {
      std::cerr << "invalid GB10 or rational reference at row " << row << '\n';
      return 2;
    }
    const auto value = bits<double>(x);
    const auto zero_word = bits<std::uint64_t>(__drcp_rz(value));
    if (zero_word != device_rz) {
      std::cerr << label << " row " << row << " toward zero expected " << std::hex << device_rz
                << " got " << zero_word << '\n';
      return 2;
    }
    const auto word = bits<std::uint64_t>(nearest(value));
    if (!toward_zero && word != device_rn) {
      std::cerr << label << " row " << row << " nearest expected " << std::hex << device_rn
                << " got " << word << '\n';
      return 2;
    }
    changed += word != device_rn;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof()) return 2;
  std::cout << changed << "/195 differences from nearest-even\n";
  return changed == 0 ? 0 : 1;
}
