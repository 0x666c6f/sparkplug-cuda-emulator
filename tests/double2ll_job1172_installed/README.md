# Installed FP64 to int64 directed rounding

GB10 job 1172 captured floor and ceiling for 18 inputs at six negative halfway
values and their immediate neighbors. Job 695 supplied five pairs, including
the minimum signed 64-bit integer. Each pair is two little-endian 64-bit
two's-complement words. The replay compares both modes with the capture and exact
rational references. Swapping the two modes must cause 19 mismatches per mode.

At −4503599627370239.5, the two modes return −4503599627370240 and
−4503599627370239. Both agree on its adjacent representable integers.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^double2ll_job1172_installed$'` from the build directory.
