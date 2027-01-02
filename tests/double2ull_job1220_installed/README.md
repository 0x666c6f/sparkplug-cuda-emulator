# Installed FP64 to uint64 directed rounding at the subnormal boundary

GB10 job 1220 supplied six missing words. Job 695 and the earlier FP64-mode
capture supplied six complete pairs. Job 930 supplied two round-up words.
Each little-endian 64-bit pair stores round-down first and round-up second.

The replay checks both signed zeros, positive subnormals, and their adjacent
normals. It also checks the largest binary64 integer below 2^64, whose result
is 0xfffffffffffff800 in both modes. All 20 words must match the capture and
exact rational references. Replacing subnormals with zero changes five
round-up words and zero round-down words.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^double2ull_job1220_installed$'` from the build directory.
