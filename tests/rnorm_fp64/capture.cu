// capture < edges: FN (a -DFN= name, norm or rnorm) of each line "dim w0 ... w39" (dim as a signed decimal, 40 double words), then, with "families",
// the result words of 3 families x 16 chunks of 2^18 vectors of words.h, as raw bytes on stdout
#include <cstdio>
#include <cstring>
#include <vector>
#include "words.h"
__global__ void k(const int* d, const double* p, double* r, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) r[i] = FN(d[i], p + 40 * size_t(i)); }
static void run(const std::vector<int>& d, const std::vector<unsigned long long>& w, std::vector<unsigned long long>& r) {
  const int n = int(d.size()); int* dd; double *dp, *dr; cudaMalloc(&dd, n * 4); cudaMalloc(&dp, w.size() * 8); cudaMalloc(&dr, n * 8);
  cudaMemcpy(dd, d.data(), n * 4, cudaMemcpyHostToDevice); cudaMemcpy(dp, w.data(), w.size() * 8, cudaMemcpyHostToDevice);
  k<<<(n + 255) / 256, 256>>>(dd, dp, dr, n); r.resize(n);
  if (cudaMemcpy(r.data(), dr, n * 8, cudaMemcpyDeviceToHost)) { std::fprintf(stderr, "cuda failed\n"); std::exit(3); }
  cudaFree(dd); cudaFree(dp); cudaFree(dr);
}
int main(int argc, char** argv) {
  std::vector<int> d; std::vector<unsigned long long> w, r;
  if (argc > 1 && !std::strcmp(argv[1], "families")) {
    for (int g = 0; g < 3; ++g) for (int c = 0; c < 16; ++c) {
      uint64_t s = family_seed(g, c); d.assign(1 << 18, 0); w.assign(40u << 18, 0);
      for (int i = 0; i < (1 << 18); ++i) { uint64_t v[40]; d[i] = family_vector(g, s, v); std::memcpy(&w[40 * size_t(i)], v, sizeof v); }
      run(d, w, r); std::fwrite(r.data(), 8, r.size(), stdout);
    }
    return 0;
  }
  int a; while (std::scanf("%d", &a) == 1) { d.push_back(a); for (int j = 0; j < 40; ++j) { unsigned long long v = 0; if (std::scanf("%llx", &v) != 1) return 2; w.push_back(v); } }
  run(d, w, r);
  for (size_t i = 0; i < d.size(); ++i) { std::printf("%d", d[i]); for (int j = 0; j < 40; ++j) std::printf(" %016llX", w[40 * i + j]); std::printf(" %016llX\n", r[i]); }
}
