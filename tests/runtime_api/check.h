#ifndef CUDA_EMULATOR_RUNTIME_API_TEST_CHECK_H
#define CUDA_EMULATOR_RUNTIME_API_TEST_CHECK_H

#include <cstdio>
#include <cstdlib>

#define CHECK_RUNTIME(condition)                                          \
  do {                                                                    \
    if (!(condition)) {                                                   \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
      std::exit(EXIT_FAILURE);                                            \
    }                                                                     \
  } while (false)

#endif
