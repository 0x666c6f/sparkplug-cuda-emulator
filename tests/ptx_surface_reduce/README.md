# Surface reductions from inline PTX

[make.py](make.py) writes the 117 `sured.b` statements that `ptxas` 13.5 takes for an `sm_121a`:

| Operation | Types |
|---|---|
| `.add` | `.u32`, `.s32`, `.u64` |
| `.min`, `.max` | `.u32`, `.s32`, `.u64`, `.s64` |
| `.and`, `.or` | `.b32` |

Each is on `.1d`, `.2d` and `.3d`, with `.trap`, `.clamp` and `.zero`. [run.cpp](run.cpp) runs them for `nvcc` and for the emulator, by way of
[inline_ptx.py](../../tools/inline_ptx.py) and [ptx_surface.h](../../emu/ptx_surface.h).

**Each kernel:**

- **Lanes:** 256, each with one statement.
- **Surface:** 16, 8 × 5 or 4 × 3 × 3 elements, as wide as the value: 4 or 8 bytes.
- **Places:** three lanes in four go to 12 places that many lanes share. The others go anywhere.
- **Outside the surface:** with `.clamp` and `.zero`, a quarter of the lanes are moved outside on one axis, by 1 to 3 places or by 2²⁰.
- **Values:** one in eight is a special value: 0, all ones, the edges of signed 32 and 64 bits, 1, or 2³²−1.

The bytes of the surface after the kernel are compared.

## The rules of a GB10

All five operations give one result whatever the order of the lanes, so the bytes after a kernel are exact.

- **Atomic:** every lane's value counts, also with 1,024 lanes at one place.
- **Outside:**
  - `.zero` changes nothing;
  - `.clamp` takes the place at the edge of each axis that is outside;
  - `.trap` ends the kernel with error 700.
- **x:** counts bytes.
  - An x that is no multiple of the size of the value ends with error 716 in all three modes, also outside.
  - A GB10 takes a 32-bit value inside an element of 8 or 16 bytes, at any multiple of 4. It does nothing on elements of 1 or 2 bytes, also with `.trap` outside.
  - The emulator takes only elements as wide as the value, and stops on the others (`stops[8]`).
- **3D:** the fourth number of a `.3d` place says nothing.

## What is compared

| Part of `check.py` | What it holds |
|---|---|
| `replay` | The 117 kernels on the emulator against the GB10 digests in [gb10.txt](gb10.txt): 19,872 bytes |
| `oracle` | The same bytes worked out in Python's whole numbers from the PTX ISA reduction and the rules above, without the emulator. They equal all 117 GB10 digests. Four wrong rules must each miss some: clamp and zero exchanged (74 digests), unsigned order (36), 32 bits of a 64-bit value (45), only the first of the lanes at one place (117) |
| `faults` | Four changes of the PTX, one at a time: `min` for `max`, `u32` for `s32`, `clamp` for `zero`, `and` for `or`. Each changes the digest of just its kernel |
| `stops` | Nine statements with one lane: four outside with `.trap` (on a GB10: error 700), four with an x that is no multiple of the value (error 716), and a 32-bit value in an element of 8 bytes, which a GB10 takes and the emulator does not |

On 31 December 2026 one GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07) ran all kernels twice, with the same bytes. Each stop case ran in a fresh process. From the
root, with a CUDA toolkit and a GB10:

```sh
mkdir out && python3 -IB tests/ptx_surface_reduce/make.py out && cp tests/ptx_surface_reduce/run.cpp out/
nvcc -std=c++17 -O2 -gencode arch=compute_121a,code=sm_121a -x cu out/run.cpp -o out/capture
out/capture all > out/gb10.bin && python3 -IB tests/ptx_surface_reduce/check.py digests out/gb10.bin   # the lines of gb10.txt
for i in 0 1 2 3 4 5 6 7 8; do out/capture stop $i > /dev/null; echo $?; done                         # 70 four times, 71 four times, 0
```
