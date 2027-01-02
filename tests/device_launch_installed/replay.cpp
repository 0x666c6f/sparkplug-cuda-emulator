// SPDX-License-Identifier: Apache-2.0
// The parent kernel of program.cu (GPU gate 2345) on the installed emulator. It prints the lines of gb10.txt that the emulator can give: modes 1 to 5,
// whose child launch a GB10 refuses, the parameter buffer of every mode, and the device-side error after a host error.
// --wrong: mode 1 asks for 1,024 threads instead of 1,025, the buffer is read 4 bytes off, and the kernel reads the host thread's error.
#include <cuda_runtime.h>
#include <launch_ex.h>
#include <last_error.h>
#include <runtime_state.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>

static int wrong = 0;
struct Args { int* out; int base; };
static void child(int* out, int base) { out[emu::B.idx.x * emu::B.dims.x + emu::B.cur->tid.x] = base + int(emu::B.idx.x * emu::B.dims.x + emu::B.cur->tid.x); }

static void parent(int* out, int* codes, int mode) {
  if (emu::B.cur->tid.x != 0 || emu::B.idx.x != 0) return;
  codes[0] = wrong ? emu::rt::peek_last_error() : cudaPeekAtLastError(); codes[1] = cudaGetLastError();
  void* buffer = cudaGetParameterBuffer(alignof(Args), sizeof(Args));
  codes[6] = buffer != nullptr; codes[7] = int((reinterpret_cast<uintptr_t>(buffer) + 4 * wrong) % 64);
  Args* a = static_cast<Args*>(buffer);
  if (a) { a->out = out; a->base = 1000; }
  dim3 grid(2), block(32);
  if (mode == 1) block = dim3(1025 - wrong);
  if (mode == 2) grid = dim3(0);
  if (mode == 3) block = dim3(32, 32, 2);
  cudaStream_t stream = mode == 4 ? cudaStreamTailLaunch : mode == 5 ? cudaStreamFireAndForget : nullptr;
  codes[2] = a ? cudaLaunchDevice((void*)child, buffer, grid, block, 0, stream) : -1;
  codes[3] = cudaPeekAtLastError(); codes[4] = cudaGetLastError(); codes[5] = cudaGetLastError();
}

static void run(int* out, int* codes, int mode) {
  void* args[] = {&out, &codes, &mode};
  const auto binding = emu::bind_basic_launch(&parent);
  cudaLaunchKernel((const void*)&parent, dim3(1), dim3(32), args, 0, nullptr);
}

int main(int argc, char** argv) {
  wrong = argc > 1 && !std::strcmp(argv[1], "--wrong");
  int out[64], codes[8];
  for (int mode : {0, 1, 2, 3, 4, 5}) {
    std::memset(out, 0xff, sizeof out); std::memset(codes, 0xff, sizeof codes);
    emu::rt::take_last_error();
    run(out, codes, mode);
    const int launch = cudaGetLastError(), sync = cudaDeviceSynchronize(), after = cudaGetLastError();
    printf("buffer mode %d: buffer %d align %d\n", mode, codes[6], codes[7]);
    if (mode == 0) continue;  // a GB10 runs this child; the emulator refuses it (cudaErrorNotSupported)
    printf("mode %d: host launch %d sync %d last %d; device peek %d last %d launch %d peek %d last %d again %d; buffer %d align %d\n",
           mode, launch, sync, after, codes[0], codes[1], codes[2], codes[3], codes[4], codes[5], codes[6], codes[7]);
    printf("mode %d out:", mode); for (int i = 0; i < 64; ++i) printf(" %d", out[i]); printf("\n");
  }
  emu::rt::record_error(cudaErrorInvalidValue);  // the host error of program.cu's cudaMemcpy(nullptr, nullptr, 4, ...)
  std::memset(codes, 0xff, sizeof codes);
  run(out, codes, 1);
  printf("host error first: device peek %d last %d\n", codes[0], codes[1]);
}
