// SPDX-License-Identifier: Apache-2.0
// The pairs of types, the questions and the operands, for nvcc (capture.cu) and for the emulator (check.cpp). check.py reads the words here as well.
#pragma once
#include <cuda/std/cmath>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define QUESTIONS(X)                                                                                                                                  \
  X(isgreater, cuda::std::isgreater(x, y)) X(isgreaterequal, cuda::std::isgreaterequal(x, y)) X(isless, cuda::std::isless(x, y))                      \
  X(islessequal, cuda::std::islessequal(x, y)) X(islessgreater, cuda::std::islessgreater(x, y)) X(isunordered, cuda::std::isunordered(x, y))
#define CLASSES(X)                                                                                                                                    \
  X(fpclassify, cuda::std::fpclassify(x)) X(isnormal, cuda::std::isnormal(x)) X(isnan, cuda::std::isnan(x)) X(isinf, cuda::std::isinf(x))              \
  X(isfinite, cuda::std::isfinite(x)) X(signbit, cuda::std::signbit(x))
#define PAIRS(P) P(float, double) P(double, float) P(float, int) P(int, float) P(float, float) P(double, double) P(int, double)

constexpr int kOperands = 28;
constexpr uint32_t kFloats[] = {0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x00400000, 0x80400000, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000, 0x00800001, 0x80800001, 0x3F800000, 0xBF800000,
                                0x3F800001, 0xBF800001, 0x40200000, 0xC0200000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7F800001, 0xFF800001, 0x7FC00000, 0xFFC00000, 0x7FFFFFFF, 0xFFFFFFFF};
// Among them 2^-149, 2^-126 less 2^-149, and 2^-126, which a subnormal float can be equal to
constexpr uint64_t kDoubles[] = {0x0000000000000000, 0x8000000000000000, 0x0000000000000001, 0x8000000000000001, 0x000FFFFFFFFFFFFF, 0x800FFFFFFFFFFFFF, 0x0010000000000000, 0x8010000000000000,
                                 0x36A0000000000000, 0xB6A0000000000000, 0x380FFFFFC0000000, 0xB80FFFFFC0000000, 0x3810000000000000, 0xB810000000000000, 0x3FF0000000000000, 0xBFF0000000000000,
                                 0x3FF0000020000000, 0xBFF0000020000000, 0x7FEFFFFFFFFFFFFF, 0xFFEFFFFFFFFFFFFF, 0x7FF0000000000000, 0xFFF0000000000000, 0x7FF0000000000001, 0xFFF0000000000001,
                                 0x7FF8000000000000, 0xFFF8000000000000, 0x7FFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF};
constexpr uint32_t kInts[] = {0x00000000, 0x00000000, 0x00000001, 0xFFFFFFFF, 0x00000002, 0xFFFFFFFE, 0x00000003, 0xFFFFFFFD, 0x7FFFFFFF, 0x80000001, 0x01000000, 0xFF000000, 0x01000001, 0xFEFFFFFF,
                              0x0107E472, 0x011ABB09, 0x012D91A0, 0x01406837, 0x01533ECE, 0x01661565, 0x0178EBFC, 0x018BC293, 0x019E992A, 0x01B16FC1, 0x01C44658, 0x01D71CEF, 0x01E9F386, 0x01FCCA1D};
template <class T> T operand(int i);
template <> inline float operand<float>(int i) { float v; memcpy(&v, kFloats + i, 4); return v; }
template <> inline double operand<double>(int i) { double v; memcpy(&v, kDoubles + i, 8); return v; }
template <> inline int operand<int>(int i) { return int(kInts[i]); }

// One line: the types, the question, and an answer for each pair, x going slowest. A class has an answer for each x.
inline void line(const char* x, const char* y, const char* question, const int* answer, int n) {
  printf("%s %s %s ", x, y, question);
  for (int i = 0; i < n; ++i) putchar('0' + answer[i]);
  putchar('\n');
}
