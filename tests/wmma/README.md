# CUDA's warp matrix functions

[mma.h](../../emu/include/mma.h) stands in for the toolkit's: `nvcuda::wmma` of the [CUDA C++ Programming Guide, 5.4.11](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-matrix-functions).
A kernel that includes `<mma.h>` compiles unchanged and gets the bits of a GB10, also in the registers of its fragments. [The scope page](../../docs/CUDA_SCOPE.md#warp-matrix-functions) has the list and the limits.

## What a GB10 does

CUDA leaves the place of an element in the fragments open. A GB10 (`sm_121a`) has one for each shape, whatever the layout in memory. Lane 4g + t has, in the order of its registers:

| Matrix | Elements |
|---|---|
| A of 16 × 16 or 16 × 8 | rows g and g + 8 in turn, with K in steps of four lanes |
| A of 32 × 16 | the same, then rows g + 16 and g + 24 |
| A of 8 × 16, 8 × 32, 8 × 128 or 8 × 4 | row g, with K in steps of four lanes |
| B of 16 × 16 or 8 × 16 | all of column g, then all of column g + 8 |
| B of 16 × 8, 32 × 8, 128 × 8 or 4 × 8 | column g |
| B of 16 × 32 | as A of 32 × 16, with columns for rows |
| C and D of 16 × 16 | columns 2t and 2t + 1 of row g and of row g + 8, then columns 2t + 8 and 2t + 9 |
| C and D of 32 × 8 and 8 × 32 | columns 2t and 2t + 1 of rows g, g + 8, g + 16 and g + 24, or with rows and columns in each other's place |
| C and D of 8 × 8 | columns 2t and 2t + 1 of row g |

An FP16 factor always has 16 elements. Where a lane has fewer of the matrix, they are there two or four times, and `mma_sync` reads the first ones.

A product is one or two instructions of 16 × 8 or 8 × 8 with [the sums measured there](../mma_forms/README.md#the-rule):

- FP16 factors with an FP16 C and an FP32 D: C is widened. With an FP32 C and an FP16 D: the FP32 result, cut off as always, is rounded once more, to nearest even.
- `tf32` is not one sum of eight products. The first four columns of K are added to C and cut off, then the other four.
- `__float_to_tf32` rounds to 10 bits of mantissa, from the middle away from zero. A NaN only loses its low 13 bits. One with nothing else in its mantissa becomes an infinity.

## What is compared

| Part | What it holds |
|---|---|
| `device` | 135 digests of a GB10 over 55,623,680 bytes. All 122 overloads of `mma_sync` and `bmma_sync`, with every layout of A, B, C and D and several strides, 48 cases each: the registers of all four fragments and the bytes of D with what lies between its lines. Nine of them again in shared memory. `fill_fragment` for 11 kinds of fragments, `__float_to_tf32` for all upper 20 bits with four lower ends, and a product of 64 × 64 in tiles |
| `stops` | 12 calls that must stop, each with its words |
| `addresses` | [addresses.cu](addresses.cu): all 75 fragments with each of their layouts, at 11 distances from an address on 64 bytes and with 11 strides from the shortest one on, in global and shared memory, with the stores of the accumulators. 4,704 cases. 4,232 match the GB10 digests, including 652 with truncated strides. The other 472 fail closed where GB10 returns error 716. [gb10-addresses.txt](gb10-addresses.txt) marks each case with `.` for success or `x` for refusal |
| `races` | 12 small kernels with the race check, in three orders of the lanes: each lane's elements count as its own loads and stores, and the wait for the warp orders nothing |

[kernels.h](kernels.h) is CUDA source, the same file for nvcc and for the emulator. The matrices are the [cases of the single instructions](../mma_forms/cases.h): special values, products around the cut, tiny and huge ones, cancellation.
That CUDA has 75 kinds of fragments and no other is checked when the test compiles.

On 29 December 2026 one GB10 (`sm_121a`, CUDA 13.5 with its own `mma.h`) gave the digests. Three captures with other numbers have the same words too, 55,623,680 in all.
On all 2³² inputs `__float_to_tf32` has this rule. `python3 -IB tests/wmma/falsify.py` builds 15 copies of the emulator with one fault each, and the digests notice each in the results meant for it. CTest does not run it.

`addresses` came twice the same on 30 December 2026. How a GB10 cuts a stride: a line begins at the whole steps of the stride times its number, but lines 8, 16 and 24 begin anew at the exact place, except in accumulators of 16 x 16.
The final capture from gpuq gate 1103 ran twice with identical digests. The inline PTX path still refuses truncated strides pending a direct capture for those instructions.

With a CUDA toolkit and a GB10, from this folder:

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -I../../emu capture.cu -o capture
./capture words 7 && python3 -IB check.py PROGRAM compare words 7    # PROGRAM is wmma of the CMake build, 7 a seed
```
