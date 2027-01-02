# Runtime memory edge cases on the installed runtime against a GB10, part 2

`program.cu` is the unchanged host program that ran on a GB10 (CUDA 13.5, driver 580.196.07, GPU gate 2608). It ran twice with the same output, `gb10.txt`, 51 lines.
Each test installs the package to a relocated folder, builds `program.cu` against it as C++, and compares one part of the output with `gb10.txt`, line for line. Each call is in its own statement, so the order is the same on every compiler.
No address is printed. Pointers are shown relative to their allocation, and memory as an FNV-1a digest of the whole buffer.

| Test | Part | What it covers |
|---|---|---|
| `runtime_malloc_pitch_large_installed` | `pitch2` | `cudaMallocPitch` of one row from 65,535 bytes to 2^32, around the 2^31 pitch |
| `runtime_memcpy2d_memory_kinds_installed` | `copy2d2` | `cudaMemcpy2D` with `cudaMemcpyDefault` between device, managed, pinned and heap memory in all 16 directions, and rows that overlap in one buffer |
| `runtime_memcpy3d_memory_kinds_installed` | `copy3d2` | `cudaMemcpy3D` between kinds of memory, an extent higher than `ysize`, depth with `ysize` 1, and `ysize` 0 |
| `runtime_memset_memory_kinds_installed` | `set2` | `cudaMemset2D` and `cudaMemset3D` of device, managed, pinned and heap memory, and `cudaMemset3D` with `ysize` below the height |
| `runtime_pointer_attributes_more_installed` | `attributes2` | `cudaPointerGetAttributes` of pool memory and its interior, managed memory attached to the host, `cudaMalloc3D` memory and its last padding byte, one byte past a device allocation, a static array, and pool memory after `cudaFreeAsync` |

Not compared: the line `set2 3d ysize 3`.
- The GB10 sets the slices of a `cudaMemset3D` one after the other. It refuses a slice that runs past the end of the allocation only when it gets there, so the slices before it are already set. `slices.cu` records this in `gb10-slices.txt` (GPU gate 2610).
- The emulator checks every row before it sets any, so it gives the same error and leaves the buffer as it was.
- That loop is `do_memset_3d_locked`, which an open lane 6 change (#1254) also edits. The slice order follows once that change is on main.
- `gb10-slices.txt` also shows a slice that lies wholly past the allocation being written without an error. The emulator refuses that.

`program.cu --wrong` changes one width, value, `ysize` or offset in each part, and each test then requires its part to differ.
