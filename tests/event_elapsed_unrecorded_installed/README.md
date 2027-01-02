# Installed elapsed-time replay with unrecorded events

The replay uses timing-enabled events on one explicit nonblocking stream. The three refusal rows require status 400 and bit-for-bit preservation of the output float and both adjacent guards. After recording and synchronizing both events, the successful measurement must be finite and nonnegative. The elapsed time itself can vary.

CUDA 13.5 GB10 gate 1219 verified both individually unrecorded cases, output and guards in legacy and per-thread default-stream modes. The existing Runtime GB10 golden file supplies the status for two unrecorded events and the successful nonnegative timing check. The replay additionally checks output and guards for those two rows.

Enable `CUDA_EMULATOR_FIXTURES` and run `ctest --test-dir BUILD_DIR -R '^event_elapsed_unrecorded_installed$' -V`.
