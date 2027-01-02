/* SPDX-License-Identifier: Apache-2.0
 * cudaOccupancyMaxPotentialClusterSize and cudaOccupancyMaxActiveClusters from C, by their C declarations in
 * cuda_runtime_api.h, with the kernels of kernels.cu as `const void *`. It prints the lines of
 * tests/cluster_occupancy_runtime/check.cpp that have a cluster attribute or a __cluster_dims__ kernel: the sweep, the
 * geometry cases and the fixed kernels, in its format. The same source runs on a GB10 and on the emulator. */
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <string.h>

const void* occupancy_kernel(int which);
int occupancy_setup(void);
int occupancy_last_error(void); /* cudaGetLastError, called in kernels.cu */

static struct dim3 d3(unsigned x, unsigned y, unsigned z) {
  struct dim3 d;
  d.x = x, d.y = y, d.z = z;
  return d;
}

static cudaLaunchAttribute cluster_attr(struct dim3 c) {
  cudaLaunchAttribute a;
  memset(&a, 0, sizeof a);
  a.id = cudaLaunchAttributeClusterDimension;
  a.val.clusterDim.x = c.x, a.val.clusterDim.y = c.y, a.val.clusterDim.z = c.z;
  return a;
}

static cudaLaunchConfig_t config(struct dim3 grid, struct dim3 block, size_t smem, cudaLaunchAttribute* attrs, unsigned n) {
  cudaLaunchConfig_t c;
  memset(&c, 0, sizeof c);
  c.gridDim = grid, c.blockDim = block, c.dynamicSmemBytes = smem, c.stream = NULL, c.attrs = attrs, c.numAttrs = n;
  return c;
}

static void query(const char* what, const void* k, const cudaLaunchConfig_t* cfg) {
  int pot = -99, act = -99;
  const int sp = cudaOccupancyMaxPotentialClusterSize(&pot, k, cfg);
  const int lp = occupancy_last_error();
  const int sa = cudaOccupancyMaxActiveClusters(&act, k, cfg);
  const int la = occupancy_last_error();
  printf("%s pot=%d,%d,%d act=%d,%d,%d\n", what, sp, lp, pot, sa, la, act);
}

int main(void) {
  static const char* const names[] = {"plain", "wide", "big", "bigwide"};
  static const int threads[] = {32, 96, 256, 512, 768, 769, 800, 1024};
  static const int smem[] = {0, 16384, 33792, 33793, 49152, 49153, 50176, 99328, 101376, 101377};
  static const unsigned shapes[16][3] = {{1, 1, 1}, {2, 1, 1}, {3, 1, 1}, {4, 1, 1}, {5, 1, 1}, {7, 1, 1}, {8, 1, 1}, {9, 1, 1},
                                         {11, 1, 1}, {12, 1, 1}, {13, 1, 1}, {16, 1, 1}, {2, 2, 2}, {1, 3, 2}, {3, 4, 1}, {2, 3, 2}};
  const int setup = occupancy_setup();
  printf("opt-in last=%d\n", setup);
  for (int k = 0; k < 4; ++k)
    for (int t = 0; t < 8; ++t)
      for (int b = 0; b < 10; ++b) {
        printf("OCC %s t=%d smem=%d", names[k], threads[t], smem[b]);
        for (int c = 0; c < 16; ++c) {
          cudaLaunchAttribute a = cluster_attr(d3(shapes[c][0], shapes[c][1], shapes[c][2]));
          const cudaLaunchConfig_t cfg = config(d3(shapes[c][0] * 4, shapes[c][1], shapes[c][2]), d3(threads[t], 1, 1), (size_t)smem[b], &a, 1);
          int pot = -99, act = -99;
          const int sp = cudaOccupancyMaxPotentialClusterSize(&pot, occupancy_kernel(k), &cfg);
          const int lp = occupancy_last_error();
          const int sa = cudaOccupancyMaxActiveClusters(&act, occupancy_kernel(k), &cfg);
          const int la = occupancy_last_error();
          if (sp || lp || sa || la) printf(" %d.%d.%d/%d.%d.%d", sp, lp, pot, sa, la, act);
          else printf(" %d/%d", pot, act);
        }
        putchar('\n');
      }

  static const struct { const char* name; unsigned grid[3], cluster[3], block[3]; } geometry[] = {
      {"grid-3-cluster-2", {3, 1, 1}, {2, 1, 1}, {32, 1, 1}},
      {"grid-6x3-cluster-2x2", {6, 3, 1}, {2, 2, 1}, {32, 1, 1}},
      {"grid-4x4x3-cluster-2x2x2", {4, 4, 3}, {2, 2, 2}, {32, 1, 1}},
      {"cluster-0", {4, 1, 1}, {0, 1, 1}, {32, 1, 1}},
      {"cluster-2x0", {4, 2, 1}, {2, 0, 1}, {32, 1, 1}},
      {"cluster-1x1x0", {4, 1, 1}, {1, 1, 0}, {32, 1, 1}},
      {"threads-0", {4, 1, 1}, {2, 1, 1}, {0, 1, 1}},
      {"threads-1025", {4, 1, 1}, {2, 1, 1}, {1025, 1, 1}},
      {"block-32x32x2", {4, 1, 1}, {2, 1, 1}, {32, 32, 2}},
      {"block-16x16x4", {4, 1, 1}, {2, 1, 1}, {16, 16, 4}},
      {"block-1x1x64", {4, 1, 1}, {2, 1, 1}, {1, 1, 64}},
      {"block-1x1x65", {4, 1, 1}, {2, 1, 1}, {1, 1, 65}},
      {"grid-0", {0, 1, 1}, {2, 1, 1}, {32, 1, 1}},
  };
  char what[96];
  for (size_t g = 0; g < sizeof geometry / sizeof geometry[0]; ++g)
    for (int k = 0; k < 4; ++k) {
      cudaLaunchAttribute a = cluster_attr(d3(geometry[g].cluster[0], geometry[g].cluster[1], geometry[g].cluster[2]));
      const cudaLaunchConfig_t cfg = config(d3(geometry[g].grid[0], geometry[g].grid[1], geometry[g].grid[2]),
                                            d3(geometry[g].block[0], geometry[g].block[1], geometry[g].block[2]), 0, &a, 1);
      snprintf(what, sizeof what, "EDGE %s %s", names[k], geometry[g].name);
      query(what, occupancy_kernel(k), &cfg);
    }

  /* __cluster_dims__ kernels: no attribute, the same shape, another shape. */
  static const struct { const char* name; int kernel; unsigned grid[3]; int width; } fixed[] = {
      {"fixed", 4, {4, 1, 1}, 0}, {"fixed", 4, {4, 1, 1}, 2}, {"fixed", 4, {4, 1, 1}, 4}, {"fixed", 4, {3, 1, 1}, 0},
      {"fixed8", 5, {4, 2, 2}, 0}, {"fixed8", 5, {4, 2, 2}, 8}, {"fixed8", 5, {4, 2, 3}, 0}};
  for (size_t f = 0; f < sizeof fixed / sizeof fixed[0]; ++f) {
    cudaLaunchAttribute a = cluster_attr(fixed[f].width == 8 ? d3(2, 2, 2) : d3((unsigned)fixed[f].width, 1, 1));
    const cudaLaunchConfig_t cfg = config(d3(fixed[f].grid[0], fixed[f].grid[1], fixed[f].grid[2]), d3(32, 1, 1), 0, &a,
                                          fixed[f].width ? 1u : 0u);
    snprintf(what, sizeof what, "EDGE %s grid=%u,%u,%u width=%d", fixed[f].name, fixed[f].grid[0], fixed[f].grid[1],
             fixed[f].grid[2], fixed[f].width);
    query(what, occupancy_kernel(fixed[f].kernel), &cfg);
  }
  return 0;
}
