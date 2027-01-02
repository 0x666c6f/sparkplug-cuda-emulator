# `libcudacxx_mdspan_submdspan_rank_reduction`

Verifies multi-axis rank-reducing `cuda::std::submdspan` on a 3D padded `layout_stride` source (`extents<2, 5, 4>`, strides `{61, 11, 2}`) against a GB10 (`sm_121a`, CUDA 13.5, `gpuq` gate job `1611`) hardware capture (`golden.txt`, 138 `uint32_t` words, SHA-256 `5994208ad02143b970487915de89dd9fd3afad54c26e641523feaecc28cfe2d0`).

- **Case A (`3D -> 1D`):** `(size_t{1}, strided_slice<size_t, size_t, size_t>{1, 4, 2}, size_t{2})` -> `layout_stride`, `rank=1`, `extent=[2]`, `stride=[22]`, mapping/handle offset `76`, element offsets `[76, 98]`.
- **Case B (`3D -> 0D`):** `(size_t{1}, size_t{2}, size_t{3})` -> `layout_stride`, `rank=0`, `size=1`, mapping/handle/element offset `89`.
- **Nominal replay:** `138/138` words bit-exact, `125/128` backing words untouched.
- **Wrong-axis control (`-DFAULT_WRONG_AXIS`, `kAxis0=0` vs `1`):** requires exact `8/138` word differences at `[15, 37, 76, 98, 130, 131, 135, 136]`.
- **Wrong-offset control (`-DFAULT_WRONG_OFFSET`, Case B offset `90` vs `89`):** requires exact `5/138` word differences at `[89, 90, 133, 134, 137]`.
- **Compile control (`-DFAULT_WRONG_RANK`):** fails closed when asserting `sub_1d` has `rank() == 2` instead of `1`.
- **Installed consumer:** verifies relocated `find_package(cuda_emulator REQUIRED CONFIG)` in Debug and Release with `0` source-tree header leaks (`-H`).
