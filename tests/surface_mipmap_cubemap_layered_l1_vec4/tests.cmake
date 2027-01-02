fixture_tests(NAMES surface_mipmap_cubemap_layered_l1_vec4_read surface_mipmap_cubemap_layered_l1_vec4_read_installed surface_mipmap_cubemap_layered_l1_vec4_write surface_mipmap_cubemap_layered_l1_vec4_write_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(surface_mipmap_cubemap_layered_l1_vec4_consumer tests/surface_mipmap_cubemap_layered_l1_vec4/consumer/consumer.cpp)
target_link_libraries(surface_mipmap_cubemap_layered_l1_vec4_consumer PRIVATE cuda_emulator::cuda_emulator)
target_compile_features(surface_mipmap_cubemap_layered_l1_vec4_consumer PRIVATE cxx_std_17)
add_test(NAME surface_mipmap_cubemap_layered_l1_vec4_read COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_mipmap_cubemap_layered_l1_vec4/check.py" --part read --exe "$<TARGET_FILE:surface_mipmap_cubemap_layered_l1_vec4_consumer>")
add_test(NAME surface_mipmap_cubemap_layered_l1_vec4_read_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_mipmap_cubemap_layered_l1_vec4/check.py" --part read "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_mipmap_cubemap_layered_l1_vec4_write COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_mipmap_cubemap_layered_l1_vec4/check.py" --part write --exe "$<TARGET_FILE:surface_mipmap_cubemap_layered_l1_vec4_consumer>")
add_test(NAME surface_mipmap_cubemap_layered_l1_vec4_write_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_mipmap_cubemap_layered_l1_vec4/check.py" --part write "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_mipmap_cubemap_layered_l1_vec4_read surface_mipmap_cubemap_layered_l1_vec4_read_installed surface_mipmap_cubemap_layered_l1_vec4_write surface_mipmap_cubemap_layered_l1_vec4_write_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
