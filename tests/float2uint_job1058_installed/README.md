# Installed FP32 to uint32 rounding replay

The fixture uses __float2uint_rn for both signed zeros, halfway ties
and adjacent inputs, and the largest binary32 input below 2^32.
The __float2uint_rz control must match its separate oracle and change
exactly 46 results.

The 233 little-endian pairs contain nearest-even first and toward-zero
second, as two 32-bit integer words. GB10 gate 1058 captured 224 pairs
using CUDA 13.5 for sm_121, --fmad=false and --ftz=false. GB10 job 409
supplied the other nine pairs. The TSV stores the same input order and
independent exact-rational expectations.

Configure with BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, build
the three package libraries, and run CTest for float2uint_job1058_installed.
The fixture installs and relocates both the package and its consumer.
