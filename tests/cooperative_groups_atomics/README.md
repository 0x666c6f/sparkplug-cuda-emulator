# Cooperative-groups reductions into atomics

`tests.cmake` registers the fixtures of `tests/cooperative_groups` that pass a
`cuda::atomic` or a `const cuda::atomic_ref&` to `reduce_update_async` or
`reduce_store_async`. Their emulator build includes libcu++'s `<cuda/atomic>`
as the CUDA build does, so they are registered only when CUDA_EMULATOR_LIBCUDACXX
names libcu++: a toolkit's `include/cccl`, or, with CUDA_EMULATOR_FIXTURES, the
archive in `tests/cccl_headers`, as in hosted CI. Each fixture folder keeps its
GB10 captures, its checker and a standalone project.
