# Installed uint32 to FP32 rounding replay

The fixture tests nearest-even and toward-zero conversion of unsigned
32-bit integers. It checks zero, both sides of 2^24, halfway ties and
adjacent inputs, and the final rounding step to 2^32 at UINT32_MAX.

The golden file contains 318 little-endian pairs of 32-bit FP32 words,
nearest-even first. GB10 job 1077 captured 300 pairs with CUDA 13.5 for
sm_121 using --fmad=false and --ftz=false. GB10 job 409 records 87 and
89 supply 18 retained pairs. The TSV records inputs and independent
exact integer expectations. Substituting toward-zero rounding must
change exactly 115 results while matching its own golden words.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES, build the three package
libraries, and run CTest for uint2float_job1077_installed. The test
relocates the installed package and consumer before replay.
