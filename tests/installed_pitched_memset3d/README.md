# Installed pitched 3D memset

This standalone CPU-only check builds the library from a temporary copy, installs it, moves the install to a path containing spaces, and removes the disposable source, build, and original install prefix. A separate consumer uses `find_package(cuda_emulator)` and links `cuda_emulator::cuda_emulator` only against the moved install.

The consumer uploads a distinct byte pattern to three allocated planes of four 16-byte rows. It calls `cudaMemset3D` on a 5-byte-wide, three-row, two-plane subrectangle. It downloads the entire allocation and checks every byte: 30 touched bytes must equal the memset value, while row padding, one complete row in each touched plane, the complete third plane, and the leading and trailing guards must retain their original values. Separate zero-width, zero-height, and zero-depth calls must return `cudaSuccess` and leave the complete allocation unchanged.

The driver runs the consumer normally, requiring success. It then runs the same consumer with `--wrong-plane-stride`, which deliberately increases `ysize` by one while retaining the correct-stride oracle. The control passes only if that run fails with a byte mismatch; an API error, a build problem, or an accidental match is not accepted as a negative control.

## Run

Linux, GNU C++17, CMake 3.16 or later, Make, and Python 3.8 or later are required. From the repository root, pass a new directory outside the source tree:

```sh
python3 -B tests/installed_pitched_memset3d/check.py "$(mktemp -d)/work"
```

The work directory retains logs for every configure, build, install, run, and control step, plus `result.json`. CTest runs the check as `installed_pitched_memset3d` when `CUDA_EMULATOR_FIXTURES` is on, and removes the directory afterwards.
