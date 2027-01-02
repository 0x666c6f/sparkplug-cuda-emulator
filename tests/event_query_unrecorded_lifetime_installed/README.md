# Installed event query with independent lifetimes

The consumer completes an event on an explicit nonblocking stream, then creates a second event without recording it. It verifies two distinct non-null live handles. It queries both events, destroys the still-unrecorded event and queries the surviving completed event again. All four queries must return 0.

CUDA 13.5 GB10 gate 1303 verified the full trace in both default-stream modes. The relocated replay compares both modes and rejects injected readiness, identity and surviving-handle faults.

Enable `CUDA_EMULATOR_FIXTURES` and run `ctest --test-dir BUILD_DIR -R '^event_query_unrecorded_lifetime_installed$' -V`.
