// SPDX-License-Identifier: Apache-2.0
// For check.py: what a launch `kernel<<<blocks, threads>>>(args)` of a .cu file becomes after check.py has rewritten it to cuda_emu_launch_of.
#ifndef PTX_TEXTURE_FORMS_LAUNCH_H
#define PTX_TEXTURE_FORMS_LAUNCH_H
template <class K>
struct CudaEmuLaunch {
  K kernel;
  dim3 blocks, threads;
  template <class... A>
  void operator()(A... args) const {
    alignas(128) static thread_local unsigned char region[1 << 16];
    emu::shared_region(region, sizeof region);
    const K k = kernel;
    emu::run_grid(blocks, threads, 0, [=] { k(args...); });
  }
};
template <class K>
CudaEmuLaunch<K> cuda_emu_launch_of(K kernel, dim3 blocks, dim3 threads) { return {kernel, blocks, threads}; }
#endif
