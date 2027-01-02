// capture < edges: sincospi (-DPART=0 the sine, 1 the cosine) of each double word, then, with "families", the result words of 3 families x 16 chunks of 2^20 words, as raw bytes on stdout
#include <cstdio>
#include <cstring>
#include <vector>
#include "words.h"
__global__ void k(const double* x, double* r, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { double s, c; sincospi(x[i], &s, &c); r[i] = PART ? c : s; } }
static void run(std::vector<unsigned long long>& w) {
  const int n = int(w.size()); double *dx, *dr; cudaMalloc(&dx, n * 8); cudaMalloc(&dr, n * 8);
  cudaMemcpy(dx, w.data(), n * 8, cudaMemcpyHostToDevice); k<<<(n + 255) / 256, 256>>>(dx, dr, n);
  if (cudaMemcpy(w.data(), dr, n * 8, cudaMemcpyDeviceToHost)) { std::fprintf(stderr, "cuda failed\n"); std::exit(3); }
  cudaFree(dx); cudaFree(dr);
}
int main(int argc, char** argv) {
  if (argc > 1 && !std::strcmp(argv[1], "families")) {
    std::vector<unsigned long long> w(1 << 20);
    for (int g = 0; g < 3; ++g) for (int c = 0; c < 16; ++c) {
      uint64_t s = family_seed(g, c); for (auto& v : w) v = family_word(g, s);
      run(w); std::fwrite(w.data(), 8, w.size(), stdout);
    }
    return 0;
  }
  std::vector<unsigned long long> in; unsigned long long v; while (std::scanf("%llx", &v) == 1) in.push_back(v);
  std::vector<unsigned long long> out = in; run(out);
  for (size_t i = 0; i < in.size(); ++i) std::printf("%016llX %016llX\n", in[i], out[i]);
}
