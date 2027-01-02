# Installed elapsed-time replay with the same completed event

The installed consumer records and synchronizes two timing-enabled events on an explicit nonblocking stream. Passing the same event twice must return success and the exact positive-zero bits `00000000`. The distinct-event control must return success and a finite nonnegative duration. Both calls must preserve the adjacent guards.

The retained Runtime CUDA GB10 golden file supplies the same-event status and exact positive-zero result, plus success and nonnegative timing for the forward pair. The guard checks use local CPU evidence. The installed replay runs in both default-stream modes and injects status, negative-zero, guard and timing faults into the comparison.

Enable `CUDA_EMULATOR_FIXTURES` and run `ctest --test-dir BUILD_DIR -R '^event_elapsed_same_event_installed$' -V`.
