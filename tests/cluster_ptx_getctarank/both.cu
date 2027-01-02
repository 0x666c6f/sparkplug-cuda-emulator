// Cluster special registers, cluster barrier, DSMEM mapping and getctarank through CUDA's own <cuda/ptx>, unchanged kernel source.
// GB10: nvcc both.cu. Emulator: -include nvcc.h, -DCUDA_EMULATOR_TRANSLATE_PTX, tools/inline_ptx.py, libcuda_emulator_sim.
#ifdef CUDA_EMU_NVCC
#include "launch_ex.h"
#endif
#include <cuda/ptx>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
namespace ptx = cuda::ptx;
enum { W = 24, BX = 32, BY = 2 };
extern __shared__ uint32_t smem[];
__global__ void probe(uint32_t* out) {
  const unsigned b = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z), t = threadIdx.x + blockDim.x * threadIdx.y;
  uint32_t* o = out + (size_t(b) * blockDim.x * blockDim.y + t) * W;
  o[0] = ptx::get_sreg_clusterid_x(); o[1] = ptx::get_sreg_clusterid_y(); o[2] = ptx::get_sreg_clusterid_z();
  o[3] = ptx::get_sreg_nclusterid_x(); o[4] = ptx::get_sreg_nclusterid_y(); o[5] = ptx::get_sreg_nclusterid_z();
  o[6] = ptx::get_sreg_cluster_ctaid_x(); o[7] = ptx::get_sreg_cluster_ctaid_y(); o[8] = ptx::get_sreg_cluster_ctaid_z();
  o[9] = ptx::get_sreg_cluster_nctaid_x(); o[10] = ptx::get_sreg_cluster_nctaid_y(); o[11] = ptx::get_sreg_cluster_nctaid_z();
  const unsigned rank = ptx::get_sreg_cluster_ctarank(), n = ptx::get_sreg_cluster_nctarank();
  o[12] = rank; o[13] = n; o[14] = ptx::get_sreg_is_explicit_cluster();
  if (t == 0) smem[0] = 1000u + rank * 7u + b * 131u;
  ptx::barrier_cluster_arrive(ptx::sem_release); ptx::barrier_cluster_wait(ptx::sem_acquire);
  const unsigned peer = (rank + 1u) % n;
  uint32_t* q = static_cast<uint32_t*>(__cluster_map_shared_rank(static_cast<void*>(smem), peer));
  o[15] = *q;
#ifndef SKIP16
  o[16] = ptx::getctarank(ptx::space_cluster, q);
#endif
#ifndef SKIP17
  o[17] = ptx::getctarank(ptx::space_cluster, smem);
#endif
  o[18] = ptx::elect_sync(0xffffffffu);
  o[19] = __cluster_query_shared_rank(q);
  ptx::barrier_cluster_arrive(); ptx::barrier_cluster_wait();
  o[20] = 0xC0FFEEu;
}
struct Case { unsigned gx, gy, gz, cx, cy, cz; };
static const Case cases[] = {{4, 2, 1, 2, 1, 1}, {2, 4, 1, 1, 2, 1}, {2, 1, 4, 1, 1, 2}, {4, 2, 1, 2, 2, 1}, {8, 1, 1, 4, 1, 1},
                             {2, 2, 2, 2, 1, 2}, {1, 6, 1, 1, 3, 1}, {16, 1, 1, 8, 1, 1}, {3, 2, 1, 0, 0, 0}};
#ifdef CUDA_EMU_NVCC
alignas(128) thread_local uint32_t smem[(20 * 1024 + 4096) / 4];
#endif
int main(int argc, char** argv) {
#ifdef CUDA_EMU_NVCC
  const auto region = [] { emu::shared_region(smem, sizeof smem); };
  region(); emu::blocks_together(16u, region); emu::non_portable_clusters(probe, true);
#endif
  FILE* f = fopen(argv[1], "wb");
  for (const Case& c : cases) {
    const size_t blocks = size_t(c.gx) * c.gy * c.gz, words = blocks * BX * BY * W;
    uint32_t* d;
#ifdef CUDA_EMU_NVCC
    std::vector<uint32_t> host(words, 0xDEADBEEFu); d = host.data();
#else
    cudaMalloc(&d, words * 4); cudaMemset(d, 0xEF, words * 4);
#endif
    cudaLaunchAttribute at[1] = {}; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = c.cx; at[0].val.clusterDim.y = c.cy; at[0].val.clusterDim.z = c.cz;
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(c.gx, c.gy, c.gz); cfg.blockDim = dim3(BX, BY, 1); cfg.dynamicSmemBytes = 64; cfg.attrs = at; cfg.numAttrs = c.cx ? 1u : 0u;
    int e = cudaLaunchKernelEx(&cfg, probe, d);
    std::vector<uint32_t> h(words);
#ifdef CUDA_EMU_NVCC
    h = host;
#else
    e |= cudaDeviceSynchronize(); cudaMemcpy(h.data(), d, words * 4, cudaMemcpyDeviceToHost); cudaFree(d);
#endif
    fprintf(stderr, "case %u,%u,%u cluster %u,%u,%u launch %d\n", c.gx, c.gy, c.gz, c.cx, c.cy, c.cz, e);
    fwrite(h.data(), 4, words, f);
  }
  fclose(f); return 0;
}
