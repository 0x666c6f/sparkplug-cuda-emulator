# stacksave, stackrestore and alloca of inline PTX

`stack.cu` is one source for nvcc and for the emulator. It checks what PTX ISA 9.5 (9.7.19) defines for
`stacksave`, `stackrestore` and `alloca`, as 24 properties that do not depend on where the stack lies, for
each of 32 threads:

| Properties | What holds |
|---|---|
| 0-6 | Each `alloca` (sizes 24, 3, 100, a register, 8, 0 and 12; alignments 1, 64, 16, 256 and 4) lies below the one before, with its alignment; `alloca` of 0 bytes leaves the pointer |
| 7-8 | The bytes of each stay the thread's own, and no two overlap |
| 9-11 | `__cvta_local_to_generic` of one is local memory (`isspacep.local`, `__isLocal`) with the same bytes |
| 12-14 | After `stackrestore`, the next `alloca` is at or below the saved pointer, in the place of the first |
| 15-17 | `stacksave.u32`, `alloca.u32` and `stackrestore.u32` name the same places as the 64-bit forms |
| 18-20 | A `__noinline__` function that gives back what it took leaves the pointer as it was, and gets the same place again |
| 21 | 100 rounds of `alloca` of 256 bytes, aligned to 32, each given back |
| 22-23 | 512 bytes in a kernel of its own, whole, and given back |

`stack stop N` runs a case that a GB10 ends with error 700 (`gb10_stops.txt`): `alloca` of 2048 bytes (0), an
alignment of 2^23 (1) and `stackrestore` of a pointer 1 MiB above the saved one (2). The emulator stops with its
reason in each; for case 2 the reason is that PTX leaves it undefined.

`statements.txt` has 196 spellings of the three instructions, marked `+` for the 40 that ptxas 13.5 takes for an
`sm_121a` and `-` for those it refuses (wrong register width, alignment that is not a literal power of 2 up to 2^23,
other type names, a missing size).

## Parts

- `properties`: the emulator prints `gb10.txt` exactly (gpuq gate 2833, two identical runs).
- `stops`: the three cases stop with their reason.
- `faults`: three changes of `tools/inline_ptx.py` are caught: an alignment that is not kept fails properties 2, 4
  and 21; `stacksave.u32` of the upper half and a `stackrestore` that does nothing each end the program with a stop.
- `statements`: the translator takes and refuses exactly what ptxas does.

## Reproducing the capture

```sh
nvcc -arch=sm_121a -O2 -o stack tests/ptx_stack/stack.cu
./stack > gb10.txt
for c in 0 1 2; do ./stack stop $c; done > gb10_stops.txt
```
