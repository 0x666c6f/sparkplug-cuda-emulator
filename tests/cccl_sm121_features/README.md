# The sm_121a feature questions of `<nv/target>` in a kernel, and libcu++'s code behind them, with the answers of a GB10

`sm121_features.cu` asks, in a kernel and on the host, every `NV_HAS_FEATURE_SM_*a` and `*f` of `<nv/target>`, with `NV_PROVIDES_SM_120`, `NV_IS_EXACTLY_SM_121`, `NV_IS_DEVICE` and `NV_IS_HOST`. It also runs libcu++'s code behind `NV_HAS_FEATURE_SM_120f`: `cuda::std::saturating_add` and `saturating_sub` of 8-, 16- and 32-bit integers (`add.sat.s8x4`, `add.sat.u16x2`, ...), and `cuda::std::simd` of 8-bit lanes (`add.u8x4`, `min.s8x4`, `max.u8x4`, ...), for 4,096 rows with edge values.

- **Emulator change:** behind cccl.h, CCCL takes the emulator for nvc++, which gives every `NV_HAS_FEATURE_SM_*a` and `*f` as `NV_NO_TARGET`. emu/include/nv/target now gives the three that `nvcc -arch=sm_121a` has, `sm_121a`, `sm_121f` and `sm_120f`, as true in a kernel and false on the host (EMU-LCX-NV-TARGET-SM120F-01). So a kernel runs the same PTX as a GB10.
- **GB10:** gate 2773, twice the same, every bit. **Python:** a kernel has exactly 121a, 120f and 121f of the features and the host none; saturating and lane arithmetic are exact.
- **What the change shows:** libcu++'s fallbacks give the same values as its feature branches, so only the first word (the questions) tells them apart. The feature branches are what a GB10 runs, and each of their PTX forms runs here.
- **Control:** `-DCUDA_EMU_FAULT_NO_SM121_FEATURES` leaves the feature questions as nvc++ has them, and misses in the first word of every row.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a sm121_features.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `cccl_sm121_features_replay` holds the answers to gb10.txt, `cccl_sm121_features_faults` builds the program with each of -DCUDA_EMU_FAULT_NO_SM121_FEATURES and requires that each misses them,
and `cccl_sm121_features_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
