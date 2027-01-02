// SPDX-License-Identifier: Apache-2.0
// libcudacxx_mixed_compare    the emulator's answers, as answers.txt has a GB10's: see README.md
#include "operands.h"

template <class T, class U> static void ask(const char* t, const char* u) {
  static int answer[kOperands * kOperands];
  static volatile T a;  // volatile, so that the compiler does not work the answers out
  static volatile U b;
#define X(name, question)                                                                                                                  \
  for (int i = 0; i < kOperands * kOperands; ++i) { a = operand<T>(i / kOperands), b = operand<U>(i % kOperands); const T x = a; const U y = b; answer[i] = int(question); } \
  line(t, u, #name, answer, kOperands * kOperands);
  QUESTIONS(X)
#undef X
}
int main() {
#define P(T, U) ask<T, U>(#T, #U);
  PAIRS(P)
#undef P
  int answer[kOperands];
  volatile double a;
#define X(name, question)                                                                       \
  for (int i = 0; i < kOperands; ++i) { a = operand<double>(i); const double x = a; answer[i] = int(question); } \
  line("double", "-", #name, answer, kOperands);
  CLASSES(X)
#undef X
}
