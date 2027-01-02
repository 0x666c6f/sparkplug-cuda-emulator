# tests/cluster_async_peer/check.cpp (peer DSMEM read after __pipeline_memcpy_async and the cluster barrier) built against
# a relocated install: the plain and cuda_emulator::races builds, and a wrong-rank build that has to be refused.
fixture_tests(NAMES cluster_async_peer_installed cluster_async_peer_installed_wrong_rank NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME cluster_async_peer_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_async_peer_installed/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME cluster_async_peer_installed_wrong_rank COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_async_peer_installed/installed.py" --wrong-rank "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_async_peer_installed cluster_async_peer_installed_wrong_rank
  PROPERTIES LABELS standalone_fixture TIMEOUT 600 RUN_SERIAL TRUE)
