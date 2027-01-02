# Surface reads and writes from inline PTX

[make.py](make.py) writes the two kernels of the [C++ surface test](../surface/README.md) with `suld.b` and `sust.b`: 420 statements for `nvcc` and for the emulator, by way of [inline_ptx.py](../../tools/inline_ptx.py). Everything else is that test: its launcher, its cases with
places far outside, and its GB10 digests. The place says by which of the names with as many bytes a lane reads and writes, among them `.v4.b8` for one number of 32 bits, and registers of FP32 and FP64.

| Part of `check.py` | What it holds |
|---|---|
| `replay` | 668,340 bytes for 1D, 2D, 3D and layered surfaces, each read before and after a write, and the whole array after it. 22 places outside stop with `.trap` |
| `faults` | Four changes of the PTX, one at a time. Each shows in the digest of its geometry |
| `stops` | A name of another geometry, one of another size, and a surface that does not live |
| `statements` | 572 spellings of `suld`, `sust`, `sured` and `suq` that `ptxas` 13.5 takes for an `sm_121a`: 453 taken, 119 refused. The 117 of `sured.b` are in [ptx_surface_reduce](../ptx_surface_reduce/README.md) |

On 29 December 2026 one GB10 (`sm_121a`, CUDA 13.5) ran the same kernels twice, for cubemaps too: 2,955,870 bytes of the first capture of the C++ test and 4,137,900 of the second one, all with the digests that are there. From the root, with a CUDA toolkit and a GB10:

```sh
mkdir out && python3 -IB tests/ptx_surface/make.py out
nvcc -std=c++17 -gencode arch=compute_121a,code=sm_121a -x cu out/run.cpp -o out/capture
python3 -IB tests/surface/check.py out/capture --device --vectors
```
