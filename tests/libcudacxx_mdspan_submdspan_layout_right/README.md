# `cuda::std::submdspan` of a `layout_right` source, held to nvcc 13.5 and to the mapping of ISO C++26

`submdspan.cu` slices a `layout_right` mdspan of 3 x 4, with static extents and then with `dextents`. It uses five slice lists:
- `(pair{0, 3}, pair{1, 3})` and `(pair{1, 3}, pair{0, 2})`: two ranges;
- `(full_extent, 2)`: a column, of rank 1;
- `(full_extent, full_extent)`: the whole;
- `(2, 1)`: one element, of rank 0.

For each of the 10 results it records:
- the layout type as CCCL 3.5.0 gives it (1 `layout_right`, 2 `layout_left`, 3 `layout_stride`);
- the rank, the extents, the strides, the offset in the backing array, `required_span_size`, `is_unique`, `is_exhaustive` and `is_strided`;
- the backing offset of every element. That is 162 words.

No existing fixture slices `layout_right` this way. tests/libcudacxx_mdspan_submdspan_full_extent and strided_slice slice `layout_stride`, and dynamic_layout_left slices `layout_left`.

- **Reference, CPU only:** the same source built by nvcc 13.5 (V13.5.79, CCCL 3.5.0) for the host, identical in C++17 and C++20. `nvcc135.txt` holds the SHA-256 of its words and its 10 layout codes. `submdspan` is header code, computed on the host here; no GB10 result is claimed.
- **Python:** every word but the layout codes is what the mapping arithmetic of ISO C++26 [mdspan.sub.map] gives from the source's strides `[4, 1]`: the extents of the ranges, the strides of the kept ranks, the offset of the starts, the span, and the offset of each element.
- **Control `-DFAULT_WRONG_MAPPING`** takes the source as `layout_left`: 80 words miss and the layout codes change.
- The program refuses an IN from `check.py --inputs` with another name.
- For nvcc: `nvcc -std=c++20 -x cu submdspan.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --reference`.

## Upstream CCCL 3.5.0 defect, not compared here

CCCL 3.5.0 gives `submdspan(layout_right 3 x 4, full_extent, pair{1, 3})` as `layout_right` with strides `[2, 1]`, offset 1 and span 6. ISO C++26 gives strides `[4, 1]` with offset 1. With CCCL's answer, element (1, 0) is at backing offset 3, not 5. The cause is in `cuda/std/__mdspan/submdspan_mapping.h` (`__can_layout_right` looks for `full_extent` from the left). nvcc 13.5 gives the same answer, so a CUDA 13.5 program gets it too. This test leaves that slice out. Related, and also left out: for `(pair{1, 3}, full_extent)`, `(pair{0, 2}, full_extent)`, `(size_t{1}, full_extent)` and `(size_t{2}, pair{1, 4})`, CCCL gives `layout_stride` where ISO C++26 keeps `layout_right`. Their strides and offsets are right.

CTest: `libcudacxx_mdspan_submdspan_layout_right_replay` holds the words to nvcc135.txt, `libcudacxx_mdspan_submdspan_layout_right_faults` builds the program with -DFAULT_WRONG_MAPPING and requires that it misses them, and `libcudacxx_mdspan_submdspan_layout_right_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
