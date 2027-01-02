# Hosted CPU stream callback signature test

Configure the emulator with CUDA_EMULATOR_FIXTURES=ON, build it, then use
ctest --test-dir BUILD_DIR -R '^installed_runtime_stream_callback_signature$'.

The C++17 fixture uses the relocated CMake package. It compiles the original
two exact CUDA 13.5 signature assertions, then requires the callback typedef
mutation and the callback-registration declaration mutation to fail at their
respective assertions. The SDK comparison was verified separately. This test
needs no CUDA toolkit, GPU, consumer link step or Runtime API call.
