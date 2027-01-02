# Installed signed int64 to FP32 rounding replay

The fixture uses __ll2float_rn for zero, both signed int64 endpoints,
and integers adjacent to halfway ties. Substituting __ll2float_rz
must match its separate oracle and change exactly 161 results.

The 325 little-endian pairs contain nearest-even first and toward-zero
second, as two binary32 words. GB10 gate 1036 captured 311 pairs using
CUDA 13.5 for sm_121, --fmad=false and --ftz=false. GB10 job 409
supplied the other 14 pairs. The TSV stores the same input order and
independent integer-derived expectations.

Configure with BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, build
the three package libraries, and run CTest for ll2float_job1036_installed.
The fixture installs and relocates both the package and its consumer.
