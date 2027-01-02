# ld.global.nc in CUB's mode

`emu/cccl.h` defines `CUDA_EMU_CCCL` for CUB, Thrust and libcu++ of a CUDA toolkit. CUB loads its whole input with `ld.global.nc`, and that input is any global memory the kernel only reads, not weights bound with `emu::weights`. So in that mode the weights check is left out. Before this fixture, only `load()` left it out. `cache_load()`, which the typed, narrow and sign-extending forms take, did not, and CUB of CUDA 13.5 stopped in `cccl_replay` with "an __ldg of what is no weight".

`run.cu` holds the 520 operand forms of [ptx_global_nc_displacement](../ptx_global_nc_displacement/README.md), all 130 `ld.global.nc` spellings with four displacements, on input that is bound as no weight. `check.py` builds it twice:

- with `-DCUDA_EMU_CCCL`: every form loads, with the 133,120 bytes of that fixture's GB10 capture, in ascending, descending and seeded block order;
- with `-DCUDA_EMU_CCCL`, a misaligned `v4.b64` still stops ("null or misaligned"): only the weights check is left out;
- without it: the first form stops with "no weight", as before.

With the headers of main before this change, the first run stops at the first typed form. That is the red side. Synthetic CPU test: the GB10 bytes are reused, and nothing is claimed about a device's cache or order.
