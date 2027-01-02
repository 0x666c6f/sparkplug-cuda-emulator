# SPDX-License-Identifier: Apache-2.0
fixture_tests(NAMES cg_thread_group_num_threads_signature)
add_test(NAME cg_thread_group_num_threads_signature
  COMMAND python3 -IB "${CMAKE_CURRENT_LIST_DIR}/check.py"
          "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
set_tests_properties(cg_thread_group_num_threads_signature PROPERTIES TIMEOUT 30)
