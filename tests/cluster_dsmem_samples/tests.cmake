fixture_tests(NAMES cluster_dsmem_sample_histogram cluster_dsmem_sample_histogram_installed cluster_dsmem_sample_reduce cluster_dsmem_sample_reduce_installed cluster_dsmem_sample_pipeline cluster_dsmem_sample_pipeline_installed cluster_dsmem_sample_scan cluster_dsmem_sample_scan_installed cluster_dsmem_sample_allgather cluster_dsmem_sample_allgather_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_dsmem_sample_histogram tests/cluster_dsmem_samples/histogram.cpp)
target_link_libraries(cluster_dsmem_sample_histogram PRIVATE cuda_emulator::races)
add_test(NAME cluster_dsmem_sample_histogram COMMAND cluster_dsmem_sample_histogram)
add_test(NAME cluster_dsmem_sample_histogram_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_samples/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" histogram)
set_tests_properties(cluster_dsmem_sample_histogram cluster_dsmem_sample_histogram_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
add_executable(cluster_dsmem_sample_reduce tests/cluster_dsmem_samples/reduce.cpp)
target_link_libraries(cluster_dsmem_sample_reduce PRIVATE cuda_emulator::races)
add_test(NAME cluster_dsmem_sample_reduce COMMAND cluster_dsmem_sample_reduce)
add_test(NAME cluster_dsmem_sample_reduce_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_samples/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" reduce)
set_tests_properties(cluster_dsmem_sample_reduce cluster_dsmem_sample_reduce_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
add_executable(cluster_dsmem_sample_pipeline tests/cluster_dsmem_samples/pipeline.cpp)
target_link_libraries(cluster_dsmem_sample_pipeline PRIVATE cuda_emulator::races)
add_test(NAME cluster_dsmem_sample_pipeline COMMAND cluster_dsmem_sample_pipeline)
add_test(NAME cluster_dsmem_sample_pipeline_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_samples/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" pipeline)
set_tests_properties(cluster_dsmem_sample_pipeline cluster_dsmem_sample_pipeline_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
add_executable(cluster_dsmem_sample_scan tests/cluster_dsmem_samples/scan.cpp)
target_link_libraries(cluster_dsmem_sample_scan PRIVATE cuda_emulator::races)
add_test(NAME cluster_dsmem_sample_scan COMMAND cluster_dsmem_sample_scan)
add_test(NAME cluster_dsmem_sample_scan_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_samples/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" scan)
set_tests_properties(cluster_dsmem_sample_scan cluster_dsmem_sample_scan_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
add_executable(cluster_dsmem_sample_allgather tests/cluster_dsmem_samples/allgather.cpp)
target_link_libraries(cluster_dsmem_sample_allgather PRIVATE cuda_emulator::races)
add_test(NAME cluster_dsmem_sample_allgather COMMAND cluster_dsmem_sample_allgather)
add_test(NAME cluster_dsmem_sample_allgather_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_samples/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" allgather)
set_tests_properties(cluster_dsmem_sample_allgather cluster_dsmem_sample_allgather_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
