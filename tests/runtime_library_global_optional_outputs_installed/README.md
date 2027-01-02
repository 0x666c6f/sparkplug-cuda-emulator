# Installed Runtime library global lookup

This unchanged CUDA 13.5 probe from GB10 gate 1444 checks a four-byte global and three optional-output cases. A missing symbol returns 500 with either output omitted and leaves the supplied output and guards intact. Looking up the live symbol with both outputs omitted returns 1. The relocated package must reproduce the complete GB10 trace in both default-stream modes.

Enable `CUDA_EMULATOR_FIXTURES` and run `ctest --test-dir BUILD_DIR -R '^runtime_library_global_optional_outputs_installed$' -V`.

Gate 1444 compiled the probe with CUDA 13.5, nvcc V13.5.79. Both default-stream modes exited zero and emitted identical records. The replay uses the same source and saved output, and its controls reject a changed guard or size-preservation result.
