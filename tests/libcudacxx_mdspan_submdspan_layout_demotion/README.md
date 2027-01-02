# `libcudacxx_mdspan_submdspan_layout_demotion`

Verifies layout-preserving vs layout-demoting `cuda::std::submdspan` on `layout_left` (`(full_extent, pair{1,3})` -> `layout_left`, `(pair{1,3}, full_extent)` -> `layout_stride`) and `layout_right` (`(size_t{1}, full_extent)` -> `layout_stride`) against a GB10 (`sm_121a`, CUDA 13.5) hardware capture (`golden.txt`, 34 `uint32_t` words, SHA-256 `f986dd3e61feea5db6fa3187cdc766b3c651d1da68e6c04c173fb2d290b1af0a`).

- **Nominal replay:** `34/34` words bit-exact, verifying exact layout types, extents (`[3,2]`, `[2,4]`, `[4]`), strides (`[1,3]`, `[1,3]`, `[1]`), and backing offsets (`3`, `1`, `4`).
- **Wrong-axis control (`-DFAULT_WRONG_AXIS`, `col_sub{2,4}` vs `{1,3}`):** requires exact `7/34` word differences.
- **Compile control (`-DFAULT_WRONG_LAYOUT`):** fails closed when asserting `sub_ld` has `layout_left` instead of `layout_stride`.
- **Installed consumer:** verifies relocated `find_package(cuda_emulator REQUIRED CONFIG)` with `0` source-tree header leaks (`-H`).
- **Upstream CCCL 3.5.0 note:** Kept distinct from the upstream CCCL 3.5.0 `__can_layout_right` defect (`cuda/std/__mdspan/submdspan_mapping.h:234-275`), where `(full_extent, pair{1,3})` on `layout_right` wrongly preserves `layout_right`.
