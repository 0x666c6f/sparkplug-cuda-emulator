# Opt-in CUDA 13.5 accurate tanf replay

The `tanf_full_replay` target compares all 256 ordered chunk digests and
the independent sample in keep and FTZ against the CUDA 13.5 Spark A GB10
reference. The fixture binds the native inventory, frozen Release CPU
proof and all 16 checkpoints. The target runs only when explicitly
requested.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_TANF_REPLAY_PART=3
cmake --build build --target tanf_full_replay
```

Leave `CUDA_EMULATOR_TANF_REPLAY_PART` empty to select the full domain.
Checkpoint reuse requires the same reference and executable hashes.
The existing bounded `accurate_math_keep` and `accurate_math_ftz` CTests
check the accurate tanf sample in ordinary hosted jobs.
