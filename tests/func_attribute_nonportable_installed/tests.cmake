# cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, value) on the installed runtime against GB10 gate 2576.
fixture_tests(NAMES func_attribute_nonportable_installed func_attribute_nonportable_refusal_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME func_attribute_nonportable_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/func_attribute_nonportable_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" replay)
add_test(NAME func_attribute_nonportable_refusal_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/func_attribute_nonportable_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" refusal)
set_tests_properties(func_attribute_nonportable_installed func_attribute_nonportable_refusal_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
