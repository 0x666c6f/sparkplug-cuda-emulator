# Installed FP32 to uint32 directed rounding at the negative subnormal boundary

GB10 job 1292 captured three pairs. Nine retained pairs were authenticated
against the generic-source and rounding-suite GB10 column digests. Each
pair contains two little-endian 32-bit words, round-down first and round-up second.

The replay checks both signed zeros, negative subnormals, negative normal
controls, and the smallest positive subnormal and normal. All 24 words must
match the capture and exact rational reference. Every negative input rounds
to zero in both directions. Replacing subnormals with same-sign zeros changes
only the positive subnormal, whose round-up result falls from one to zero.
The first positive normal still rounds up to one.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^float2uint_job1292_installed$'` from the build directory.
