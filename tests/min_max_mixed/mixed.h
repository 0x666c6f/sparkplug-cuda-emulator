// SPDX-License-Identifier: Apache-2.0
// min and max of two numbers of different types up to an int: the same text for the GPU and the emulator. For each pair the answer and the size and sign of its type.
#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define BOTH __host__ __device__
#else
#define BOTH
#endif

// X(number, function, first type, second type)
#define FORMS(X) \
  X(0, min, bool, signed char) X(1, min, bool, unsigned char) X(2, min, bool, char) X(3, min, bool, short) \
  X(4, min, bool, unsigned short) X(5, min, bool, int) X(6, min, bool, unsigned) X(7, min, signed char, bool) \
  X(8, min, signed char, unsigned char) X(9, min, signed char, char) X(10, min, signed char, short) X(11, min, signed char, unsigned short) \
  X(12, min, signed char, int) X(13, min, signed char, unsigned) X(14, min, unsigned char, bool) X(15, min, unsigned char, signed char) \
  X(16, min, unsigned char, char) X(17, min, unsigned char, short) X(18, min, unsigned char, unsigned short) X(19, min, unsigned char, int) \
  X(20, min, unsigned char, unsigned) X(21, min, char, bool) X(22, min, char, signed char) X(23, min, char, unsigned char) \
  X(24, min, char, short) X(25, min, char, unsigned short) X(26, min, char, int) X(27, min, char, unsigned) \
  X(28, min, short, bool) X(29, min, short, signed char) X(30, min, short, unsigned char) X(31, min, short, char) \
  X(32, min, short, unsigned short) X(33, min, short, int) X(34, min, short, unsigned) X(35, min, unsigned short, bool) \
  X(36, min, unsigned short, signed char) X(37, min, unsigned short, unsigned char) X(38, min, unsigned short, char) X(39, min, unsigned short, short) \
  X(40, min, unsigned short, int) X(41, min, unsigned short, unsigned) X(42, min, int, bool) X(43, min, int, signed char) \
  X(44, min, int, unsigned char) X(45, min, int, char) X(46, min, int, short) X(47, min, int, unsigned short) \
  X(48, min, int, unsigned) X(49, min, unsigned, bool) X(50, min, unsigned, signed char) X(51, min, unsigned, unsigned char) \
  X(52, min, unsigned, char) X(53, min, unsigned, short) X(54, min, unsigned, unsigned short) X(55, min, unsigned, int) \
  X(56, max, bool, signed char) X(57, max, bool, unsigned char) X(58, max, bool, char) X(59, max, bool, short) \
  X(60, max, bool, unsigned short) X(61, max, bool, int) X(62, max, bool, unsigned) X(63, max, signed char, bool) \
  X(64, max, signed char, unsigned char) X(65, max, signed char, char) X(66, max, signed char, short) X(67, max, signed char, unsigned short) \
  X(68, max, signed char, int) X(69, max, signed char, unsigned) X(70, max, unsigned char, bool) X(71, max, unsigned char, signed char) \
  X(72, max, unsigned char, char) X(73, max, unsigned char, short) X(74, max, unsigned char, unsigned short) X(75, max, unsigned char, int) \
  X(76, max, unsigned char, unsigned) X(77, max, char, bool) X(78, max, char, signed char) X(79, max, char, unsigned char) \
  X(80, max, char, short) X(81, max, char, unsigned short) X(82, max, char, int) X(83, max, char, unsigned) \
  X(84, max, short, bool) X(85, max, short, signed char) X(86, max, short, unsigned char) X(87, max, short, char) \
  X(88, max, short, unsigned short) X(89, max, short, int) X(90, max, short, unsigned) X(91, max, unsigned short, bool) \
  X(92, max, unsigned short, signed char) X(93, max, unsigned short, unsigned char) X(94, max, unsigned short, char) X(95, max, unsigned short, short) \
  X(96, max, unsigned short, int) X(97, max, unsigned short, unsigned) X(98, max, int, bool) X(99, max, int, signed char) \
  X(100, max, int, unsigned char) X(101, max, int, char) X(102, max, int, short) X(103, max, int, unsigned short) \
  X(104, max, int, unsigned) X(105, max, unsigned, bool) X(106, max, unsigned, signed char) X(107, max, unsigned, unsigned char) \
  X(108, max, unsigned, char) X(109, max, unsigned, short) X(110, max, unsigned, unsigned short) X(111, max, unsigned, int)
constexpr int kForms = 112;
constexpr uint32_t kNumbers = 32, kPairs = kNumbers * kNumbers;

// The limits of each type and their neighbors, small numbers of both signs and some between
template <class T> BOTH inline T number(uint32_t i) {
  const uint32_t w[kNumbers] = {0, 1, 2, 3, 100, 0x7E, 0x7F, 0x80, 0x81, 0xC8, 0xFE, 0xFF, 0x100, 0x1234, 0x7FFE, 0x7FFF, 0x8000, 0x8001, 0xABCD, 0xFFFE, 0xFFFF, 0x10000, 0x7FFFFFFE, 0x7FFFFFFF, 0x80000000, 0x80000001,
                                0xFFFF7FFF, 0xFFFF8000, 0xFFFFFF7F, 0xFFFFFF80, 0xFFFFFFFE, 0xFFFFFFFF};
  return T(w[i]);
}
struct Words { uint32_t answer, type; };  // type: its size, and 256 if it has a sign
template <class R> BOTH inline Words words(R r) { return {uint32_t(r), uint32_t(sizeof(R)) + (R(-1) < R(0) ? 256u : 0u)}; }
