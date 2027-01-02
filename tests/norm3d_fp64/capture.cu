// capture < edges: FN (a -DFN= name) of ARITY doubles (-DARITY=) for each line of ARITY words, then, with "families", the result words of 3 families x 16 chunks
// of 2^20 answers, each from ARITY words of the family one after the other, as raw bytes on stdout; a NaN
// answer of two or more NaN arguments as 7FF8000000000000
#include <cstdio>
#include <cstring>
#include <vector>
#include "words.h"
__global__ void k(const double* x, double* r, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double* a = x + ARITY * i;
#if ARITY == 2
  r[i] = FN(a[0], a[1]);
#elif ARITY == 3
  r[i] = FN(a[0], a[1], a[2]);
#else
  r[i] = FN(a[0], a[1], a[2], a[3]);
#endif
}
static void run(const std::vector<unsigned long long>& in, std::vector<unsigned long long>& out) {
  const int n = int(out.size()); double *dx, *dr; cudaMalloc(&dx, in.size() * 8); cudaMalloc(&dr, n * 8);
  cudaMemcpy(dx, in.data(), in.size() * 8, cudaMemcpyHostToDevice); k<<<(n + 255) / 256, 256>>>(dx, dr, n);
  if (cudaMemcpy(out.data(), dr, n * 8, cudaMemcpyDeviceToHost)) { std::fprintf(stderr, "cuda failed\n"); std::exit(3); }
  cudaFree(dx); cudaFree(dr);
}
int main(int argc, char** argv) {
  if (argc > 1 && !std::strcmp(argv[1], "families")) {
    std::vector<unsigned long long> in(ARITY << 20), out(1 << 20);
    for (int g = 0; g < 3; ++g) for (int c = 0; c < 16; ++c) {
      uint64_t s = family_seed(g, c); for (auto& v : in) v = family_word(g, s);
      run(in, out);
      for (size_t i = 0; i < out.size(); ++i) {  // of two or more NaN arguments the GB10's NaN depends on its register order: it counts as the NaN 7FF8000000000000
        int nans = 0;
        for (int j = 0; j < ARITY; ++j) nans += (in[ARITY * i + j] & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull;
        if (nans > 1 && (out[i] & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull) out[i] = 0x7FF8000000000000ull;
      }
      std::fwrite(out.data(), 8, out.size(), stdout);
    }
    return 0;
  }
  std::vector<unsigned long long> in; unsigned long long v; while (std::scanf("%llx", &v) == 1) in.push_back(v);
  std::vector<unsigned long long> out(in.size() / ARITY); run(in, out);
  for (size_t i = 0; i < out.size(); ++i) { for (int j = 0; j < ARITY; ++j) std::printf("%016llX ", in[ARITY * i + j]); std::printf("%016llX\n", out[i]); }
}
