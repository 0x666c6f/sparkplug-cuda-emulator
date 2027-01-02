# `libcudacxx_mdspan_submdspan_dynamic_strided`

Verifies a dynamic-extents (`cuda::std::dextents<size_t, 2>(8, 5)`) `cuda::std::layout_right` source sliced with a dynamic nonunit-step `cuda::std::strided_slice<size_t, size_t, size_t>{1, 7, 3}` on dim 0 and a retained `cuda::std::full_extent` axis on dim 1 against a GB10 (`sm_121a`, CUDA 13.5, `gpuq` gate job `1638`) hardware capture (`golden.txt`, 62 `uint32_t` words, SHA-256 `4ac3127104c266ac664da1b835d4a6f2d3ddf57baa4f588e4b1d2ecda80ee23a`).

- **Nominal replay:** `62/62` words bit-exact, `25/40` backing words untouched; demotes `layout_right` to `layout_stride`, `rank=2`, `static_extents=[dynamic_extent, dynamic_extent]`, `extents=[3, 5]`, `strides=[15, 1]`, mapping/handle offset `5`, `size=15`, element offsets `[5..9, 20..24, 35..39]`.
- **Wrong-step control (`-DFAULT_WRONG_STEP`, step `2` vs `3`):** requires exact `28/62` word differences.
- **Wrong-offset control (`-DFAULT_WRONG_OFFSET`, offset `2` vs `1`):** requires exact `44/62` word differences.
- **Compile control (`-DFAULT_WRONG_LAYOUT`):** fails closed when asserting `sub` retains `layout_right` instead of demoting to `layout_stride`.
- **Installed consumer:** verifies relocated `find_package(cuda_emulator REQUIRED CONFIG)` in Release and Debug with `0` source-tree header leaks (`-H`).
