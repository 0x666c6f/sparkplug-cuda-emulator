# Installed stream wait flag refusal

Configure the emulator with CUDA_EMULATOR_FIXTURES=ON, build it, then use
ctest --test-dir BUILD_DIR -R '^installed_stream_wait_event_flags$'.

The C++17 consumer runs through a relocated install in the legacy and
per-thread default-stream header modes. CUDA 13.5 GB10 gate 1108 ran this
same replay in both modes and returned status 1 for wait flags 99 and
status 0 for default flags. Both valid handles passed the complete follow-up
sequence, including query, wait, event re-recording, synchronization and
destruction. The installed consumer checks the same sequence and compares
its status pair byte for byte with the capture for each mode.

The relocated runner also builds a private copy that substitutes default
flags for 99 at the refusal site. In each mode that copy must exit 1
with exactly the invalid-flags assertion.
