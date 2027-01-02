fixture_tests(NAMES capture_guard_export)
add_executable(capture_guard_export_probe tests/capture_guard_export/probe.cpp)
target_link_libraries(capture_guard_export_probe PRIVATE cuda_emulator_sim)
add_test(NAME capture_guard_export COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/capture_guard_export/check.py"
  "$<TARGET_FILE:capture_guard_export_probe>" "$<TARGET_FILE:cuda_emulator_sim>" "${CMAKE_NM}")
set_tests_properties(capture_guard_export PROPERTIES TIMEOUT 60)
