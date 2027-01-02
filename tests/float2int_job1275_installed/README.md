# Installed FP32 to int32 directed rounding at the negative subnormal boundary

GB10 job 1275 captured three pairs. Seven retained pairs were authenticated
against the generic-source and rounding-suite GB10 column digests. Each
pair contains two little-endian 32-bit words, round-down first and round-up second.

The replay checks both signed zeros, negative subnormals and their first
two normal neighbors, and the exact INT32_MIN. All 20 words must match the
capture and exact rational reference. Replacing subnormals with same-sign
zeros changes five round-down results and zero round-up results.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^float2int_job1275_installed$'` from the build directory.
