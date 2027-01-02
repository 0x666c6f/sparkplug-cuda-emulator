// SPDX-License-Identifier: Apache-2.0
// program.cu (GPU gate 2395) on the installed emulator: the same host calls and lines. Its <<<1, 1025>>> launch is cudaLaunchKernel of a bound kernel here.
// --wrong: each declared code is answered with the next one's text, each undeclared code is asked as the declared one below it, each failing launch has 1,024 threads, and the oversized allocation is 64 bytes.
#include <cuda_runtime.h>
#include <launch_ex.h>
#include <last_error.h>  // cudaGetLastError and cudaPeekAtLastError, which the installed C API does not export yet

#include <cstdio>
#include <cstring>
#include "codes.h"

static int wrong = 0;
static void text(const char* kind, int code) {
  const char* name = cudaGetErrorName(cudaError_t(code));
  const char* string = cudaGetErrorString(cudaError_t(code));
  printf("%s %d\t%s\t%s\n", kind, code, name ? name : "(null)", string ? string : "(null)");
}
static void empty() {}
static void launch_1025() { cudaLaunchKernel((const void*)&empty, dim3(1), dim3(1025 - wrong), nullptr, 0, nullptr); }

int main(int argc, char** argv) {
  wrong = argc > 1 && !std::strcmp(argv[1], "--wrong");
  const auto binding = emu::bind_basic_launch(&empty);
  cudaFree(nullptr);
  const int n = int(sizeof declared / sizeof *declared);
  for (int i = 0; i < n; ++i) {
    const int asked = wrong ? declared[(i + 1) % n] : declared[i];  // --wrong: the text of the next declared value
    const char* name = cudaGetErrorName(cudaError_t(asked));
    const char* string = cudaGetErrorString(cudaError_t(asked));
    printf("declared %d\t%s\t%s\n", declared[i], name ? name : "(null)", string ? string : "(null)");
  }
  int below = 0;
  for (int code : undeclared) {
    if (wrong) {
      for (int d : declared) if (d < code) below = d;
      const char* name = cudaGetErrorName(cudaError_t(below));
      const char* string = cudaGetErrorString(cudaError_t(below));
      printf("undeclared %d\t%s\t%s\n", code, name, string);
    } else {
      text("undeclared", code);
    }
  }
  printf("last after text %d\n", int(cudaGetLastError()));
  void* p = nullptr;
  const size_t huge = wrong ? 64 : size_t(1) << 62;
  cudaMalloc(&p, huge);
  launch_1025();
  {  // one call after the other, in this order
    const int peek = int(cudaPeekAtLastError());
    const int last = int(cudaGetLastError());
    const int then = int(cudaGetLastError());
    printf("two failures: peek %d last %d then %d\n", peek, last, then);
  }
  launch_1025();
  cudaMalloc(&p, huge);
  {  // one call after the other, in this order
    const int peek = int(cudaPeekAtLastError());
    const int last = int(cudaGetLastError());
    const int then = int(cudaGetLastError());
    printf("in the other order: peek %d last %d then %d\n", peek, last, then);
  }
  launch_1025();
  const int ok = int(cudaMalloc(&p, 64));
  {  // one call after the other, in this order
    const int peek = int(cudaPeekAtLastError());
    const int last = int(cudaGetLastError());
    const int then = int(cudaGetLastError());
    printf("failure then success %d: peek %d last %d then %d\n", ok, peek, last, then);
  }
  cudaFree(p);
  launch_1025();
  const int name_only = cudaGetErrorName(cudaErrorInvalidValue)[0];
  printf("failure then text %d: last %d\n", name_only, int(cudaGetLastError()));
}
