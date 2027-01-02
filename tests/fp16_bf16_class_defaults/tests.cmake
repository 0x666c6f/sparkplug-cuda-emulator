fixture_tests(NAMES fp16_bf16_class_defaults fp16_bf16_class_defaults_installed)
set_source_files_properties(tests/fp16_bf16_class_defaults/probe.cu PROPERTIES
  LANGUAGE CXX
  COMPILE_OPTIONS "-x;c++;-include;launch_ex.h;-include;cuda_builtins.h")
add_executable(fp16_bf16_class_defaults_probe tests/fp16_bf16_class_defaults/probe.cu tests/fp16_bf16_class_defaults/shared_region.cpp)
target_link_libraries(fp16_bf16_class_defaults_probe PRIVATE cuda_emulator::cuda_emulator)
target_compile_definitions(fp16_bf16_class_defaults_probe PRIVATE CUDA_EMU_ENABLE_HALF_CLASSES)
add_test(NAME fp16_bf16_class_defaults COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_class_defaults/check.py" "$<TARGET_FILE:fp16_bf16_class_defaults_probe>")
add_test(NAME fp16_bf16_class_defaults_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_class_defaults/check.py" --installed "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(fp16_bf16_class_defaults PROPERTIES TIMEOUT 120)
set_tests_properties(fp16_bf16_class_defaults_installed PROPERTIES TIMEOUT 300)
