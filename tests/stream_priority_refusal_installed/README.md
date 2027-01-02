# Installed priority stream creation refusal

Configure the emulator with CUDA_EMULATOR_FIXTURES=ON, build it, then use
ctest --test-dir BUILD_DIR -R '^installed_stream_priority_refusal$'.

The C++17 consumer runs against a relocated package in legacy and per-thread
default-stream header modes. CUDA 13.5 GB10 gate 1098 captured the expected
output for nonblocking priority-0 creation (status 0) and creation with the
additional flag bit 0x2 (status 1). The refusal preserves the live handle and
every guard byte. The original stream still reports nonblocking and remains
usable. A private source copy substitutes valid flags at the refusal site
and must fail the same assertion as the GB10 control in each mode.
