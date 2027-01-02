#include <rounding.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

bool read_word(std::istream& stream, std::uint64_t& word) {
  word = 0;
  for (unsigned i = 0; i < 8; ++i) {
    const auto byte = stream.get();
    if (byte == std::char_traits<char>::eof()) return false;
    word |= std::uint64_t{static_cast<unsigned char>(byte)} << (8 * i);
  }
  return true;
}

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) return 2;
  const bool swap_directions = argc == 4;
  if (swap_directions && std::string_view(argv[3]) != "--swap-directions") return 2;
  std::ifstream input(argv[1]);
  std::ifstream golden(argv[2], std::ios::binary);
  if (!input || !golden) return 2;

  unsigned down_differences = 0;
  unsigned up_differences = 0;
  for (unsigned row = 0; row < 23; ++row) {
    std::string label;
    std::uint64_t raw;
    std::uint64_t expected_down, expected_up;
    if (!(input >> label >> std::hex >> raw >> expected_down >> expected_up)) return 2;

    std::uint64_t device_down, device_up;
    if (!read_word(golden, device_down) || !read_word(golden, device_up) ||
        device_down != expected_down || device_up != expected_up) {
      std::cerr << "invalid GB10 or exact reference at row " << row << '\n';
      return 2;
    }

    double value;
    static_assert(sizeof(value) == sizeof(raw));
    std::memcpy(&value, &raw, sizeof(value));
    const auto down = static_cast<std::uint64_t>(__double2ll_rd(value));
    const auto up = static_cast<std::uint64_t>(__double2ll_ru(value));
    if (down != device_down || up != device_up) {
      std::cerr << label << " input " << std::hex << raw << " got "
                << down << ' ' << up << ", expected " << expected_down
                << ' ' << expected_up << '\n';
      return 2;
    }
    down_differences += (swap_directions ? up : down) != expected_down;
    up_differences += (swap_directions ? down : up) != expected_up;
  }
  input >> std::ws;
  if (!input.eof() || golden.peek() != std::char_traits<char>::eof()) return 2;
  std::cout << "floor differences " << down_differences
            << "/23, ceiling differences " << up_differences << "/23\n";
  return down_differences || up_differences ? 1 : 0;
}
