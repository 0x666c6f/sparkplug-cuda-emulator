# Installed stream callback signature check

This fixture compares the public CUDA 13.5 declarations of `cudaStreamCallback_t` and
`cudaStreamAddCallback` with the same declarations exported by the emulator package.
It is a CPU-only, compile-only C++17 check; it does not call either API or make any
other Runtime call.

The checker builds the emulator from a copy of its own sources, installs it, moves the
installation to a path containing spaces, and removes the original source, build, and
first-install trees. A downstream CMake object-library consumer uses only the relocated
package. The identical assertion source is also compiled with the local CUDA 13.5
headers. The consumer checks:

- `cudaStreamCallback_t` is exactly `void (CUDART_CB *)(cudaStream_t, cudaError_t, void *)`.
- `decltype(&cudaStreamAddCallback)` is exactly
  `cudaError_t (CUDARTAPI *)(cudaStream_t, cudaStreamCallback_t, void *, unsigned int)`.

The declaration audit records the presence of both declarations in both header sets
and lists any missing declaration explicitly. If the emulator declaration is absent,
the result is `GAP`, not a silent pass. No substitute declaration is injected into the
source tree or the emulator package.

Two private relocated-package controls must be rejected by the compiler:

1. Changing the callback's `cudaError_t status` parameter to `int status` must fail the
   `cudaStreamCallback_t` assertion.
2. Changing `cudaStreamAddCallback`'s `void *userData` parameter to `const void *` must
   fail the `cudaStreamAddCallback` assertion.

Run from the repository root with a new output directory:

```sh
python3 -B tests/installed_runtime_stream_callback_signature/check.py \
  /var/tmp/opencode/eval35-release Release /usr/local/cuda-13.5
python3 -B tests/installed_runtime_stream_callback_signature/check.py \
  /var/tmp/opencode/eval35-debug Debug /usr/local/cuda-13.5
```

A matching pair returns `RESULT: PASS` and exit 0. A missing declaration returns
`RESULT: GAP` and exit 1. Compiler diagnostics and relocation metadata are retained in
the output directory's `logs/` and `result.json` files.
