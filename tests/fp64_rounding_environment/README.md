# CUDA FP64 rounding under the host floating-point environment

This is a CPU conformance check of the CUDA C++ double overloads of
`rint` and `nearbyint`. The [CUDA 13.5 Double Precision Math API](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html)
specifies nearest-integer rounding with ties to even, signed zeros,
infinities and NaN results. The probe resolves both public names to a
`double (*)(double)` and invokes them with each of the four ambient host
rounding modes set and checked independently.

The finite-value oracle uses exact rational arithmetic and adds the
input sign back to a zero result. Hardware-backed rows reuse the raw
answers already recorded in [whole_double](../whole_double/README.md).
The additional rows are specification-only. For NaN payloads, compare
raw bits only where a retained capture supplies them.

The installed test moves the package before compiling its consumer.
It rejects a wrong return signature and calls the host's C routines
as a negative control for accidental host-rounding dependence. This
fixture complements the earlier `whole_double` replay, which tests the
default host environment and independently varies the FP32 FTZ switch.

The corpus contains 72 inputs, split between 52 retained GB10 rows and
20 specification-only rows. The host substitutions change 148 results
across the non-nearest host modes. Neither overload needs a declaration
or numerical implementation change for these cases.
