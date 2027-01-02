# SPDX-License-Identifier: Apache-2.0
fixture_tests(NAMES runtime_shared_mem_config_legacy_installed runtime_shared_mem_config_per_thread_installed)
set(replay python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_shared_mem_config")
add_test(NAME runtime_shared_mem_config_legacy_installed
  COMMAND ${replay} --only=runtime_shared_mem_config_legacy_installed)
add_test(NAME runtime_shared_mem_config_per_thread_installed
  COMMAND ${replay} --only=runtime_shared_mem_config_per_thread_installed)
