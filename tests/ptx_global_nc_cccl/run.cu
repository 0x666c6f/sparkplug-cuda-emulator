// The 520 ld.global.nc forms of tests/ptx_global_nc_displacement, on input that is bound as no weight.
// Built with -DCUDA_EMU_CCCL (as emu/cccl.h does for CUB and Thrust) each form loads it; built without, the first one stops.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cuda_builtins.h"
#include "ptx_traps.h"
#define DEVICE

#include "count.inc"
constexpr unsigned rows = 8, threads = 32;
struct Record { uint64_t words[4]; };
struct alignas(32) Input { uint8_t bytes[96]; };

DEVICE Record read(const uint8_t* from, unsigned slot, int fault) {
  Record out{};
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  switch (slot) {
#include "forms.inc"
  }
  return out;
}

DEVICE void evaluate(const Input* in, Record* out, int fault) {
  const unsigned lane = threadIdx.x, slot = blockIdx.x;
  if (lane < rows) out[slot * rows + lane] = read(in[lane].bytes + 32, slot, fault);
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  Input in[rows];
  for (unsigned row = 0; row < rows; ++row)
    for (unsigned i = 0; i < sizeof(Input); ++i)
      in[row].bytes[i] = uint8_t(0x87 + 37 * row + 13 * i + (i >> 2));
  std::vector<Record> out(rows * cases);
  alignas(128) static uint8_t shared[4096];
  emu::shared_region(shared, sizeof(shared));
  const bool misaligned = argc == 3 && !strcmp(argv[2], "misaligned");
  // No emu::weights: CUB's input is any global memory that the kernel only reads.
  emu::run_grid(dim3(misaligned ? 1 : cases), dim3(threads), 0, [&] {
    if (misaligned) {
      const uint64_t base = uintptr_t(in[0].bytes + 1) - 33;
      uint64_t a, b, c, d;
      asm volatile("ld.global.nc.v4.b64 {%0, %1, %2, %3}, [%4+33];" : "=l"(a), "=l"(b), "=l"(c), "=l"(d) : "l"(base) : "memory");
    } else {
      evaluate(in, out.data(), 0);
    }
  });
  auto* file = std::fopen(argv[1], "wb");
  if (!file) return 5;
  const auto count = std::fwrite(out.data(), sizeof(Record), out.size(), file);
  const int status = std::fclose(file);
  return count == out.size() && status == 0 ? 0 : 6;
}
