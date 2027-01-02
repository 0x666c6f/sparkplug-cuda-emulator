# Installed elapsed-time replay with timing disabled

The probe records and synchronizes three events on an explicit nonblocking stream. The timing-disabled event is used once as the start and once as the stop. Each refusal must return 400, preserve the output float bit for bit and leave both adjacent guards intact. The timing-enabled pair must return success and a finite nonnegative duration.

CUDA 13.5 GB10 gate 1231 verified all three rows in legacy and per-thread default-stream modes. The relocated consumer compares both modes to those rows and rejects injected status, output, guard and timing faults.

Enable `CUDA_EMULATOR_FIXTURES` and run `ctest --test-dir BUILD_DIR -R '^event_elapsed_disabled_timing_installed$' -V`.
