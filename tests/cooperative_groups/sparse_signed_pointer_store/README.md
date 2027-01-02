# Sparse asynchronous signed pointer store

Spark A GB10 job 881 captured the CUDA 13.5 public `reduce_store_async`
overload taking `int*` with `cooperative_groups::plus<int>`. Each sparse
group writes its signed sum to a guarded destination.

Set CMAKE_PREFIX_PATH to an installed cuda-emulator prefix, configure and
build this directory, then run CTest. The emulator build calls the same `reduce_store_async` from
`<cooperative_groups/reduce.h>` as the CUDA build. It replays both 64-byte captures in
ascending, descending and seeded:17 orders. The normal destinations are
-3, 2, -2 and 1. Substituting physical lane for compact rank gives
12, 41, -2 and -14. The singleton and all 12 sentinel words match.

SHA-256 for the normal capture is
`e7e9f194f15f7dade2a70f93e408eae6ce7279c29ed8d888cae798085a5c47bd`
and for the control it is
`ea8ccb30c526097b42328d86f9b9b7717b3f3e19f589ecfca58644f20658607c`.
