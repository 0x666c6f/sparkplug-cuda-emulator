# `libcudacxx_mdspan_submdspan_rank3_middle_strided`

Verifies a dynamic-extents rank-3 (`cuda::std::dextents<size_t, 3>(2, 7, 3)`) `cuda::std::layout_right` source sliced on its middle axis (dim 1) with `cuda::std::strided_slice<size_t, size_t, size_t>{1, 6, 2}` while retaining both outer axes (dim 0 and dim 2, `cuda::std::full_extent`) against a GB10 (`sm_121a`, CUDA 13.5, `gpuq` gate job `1725`) hardware capture (`golden.txt`, 69 `uint32_t` words, SHA-256 `83a8c45b87c102747c739fd9de9aeeb2af8774c4228092efa1f8580b855d7588`).

- **Nominal replay:** `69/69` words bit-exact, `24/42` backing words untouched; demotes `layout_right` to `layout_stride`, `rank=3`, `static_extents=[dynamic_extent, dynamic_extent, dynamic_extent]`, `extents=[2, 3, 3]`, `strides=[21, 6, 1]`, mapping/handle offset `3`, `size=18`, element offsets `[3..5, 9..11, 15..17, 24..26, 30..32, 36..38]`.
- **Wrong-axis control (`-DFAULT_WRONG_AXIS`, striding dim 2 vs dim 1):** requires exact `47/69` word differences.
- **Wrong-offset control (`-DFAULT_WRONG_OFFSET`, middle offset `2` vs `1`):** requires exact `56/69` word differences.
- **Compile control (`-DFAULT_WRONG_LAYOUT`):** fails closed when asserting `sub` retains `layout_right` instead of demoting to `layout_stride`.
- **Installed consumer:** verifies relocated `find_package(cuda_emulator REQUIRED CONFIG)` in Release and Debug with `0` source-tree header leaks (`-H`).
