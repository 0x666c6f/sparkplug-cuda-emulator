fixture_tests(NAMES installed_runtime_stream_callback_signature NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME installed_runtime_stream_callback_signature COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_stream_callback_signature_hosted/replay.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(installed_runtime_stream_callback_signature PROPERTIES LABELS standalone_fixture TIMEOUT 90)
