# cluster_ticket_orders: which block of a cluster arrives first, under each block and warp order of the emulator

The `cluster_schedule_orders_*` controls require only that the 6 orders give at least 2 different ticket lists. This folder records
the list each order gives. It uses `tests/cluster_schedule_orders_09/control.cpp`: in each cluster of 4 blocks, thread 0
of every block takes a ticket with `atomicAdd` on rank 0's shared counter after the cluster barrier.

- `cluster_ticket_orders`: under each of the 6 orders (default, ascending/ascending, descending/descending,
  seeded:5/seeded:7, seeded:11/interleaved:3, descending/interleaved:1), the tickets must be exactly the list in
  `emulator.json`. Every list, including the GB10's, must give each cluster of 4 the tickets 0 to 3 once. On a
  difference the test prints `mismatch: expected=<sha256> observed=<sha256>`.
- `cluster_ticket_orders_wrong_order`: each order's tickets are held to the list of every other order that has a
  different list, and each comparison has to be refused. 5 of the 6 lists are different. The default equals
  ascending/ascending for this kernel, so 28 comparisons are refused.

`gb10-2585.txt` is GB10 gate 2585: the kernel of this `control.cpp` (the source differs only in the comment of line 2)
built with nvcc for sm_121a and run 20 times, all with exit 0 and one ticket list. On the GB10, rank 0's block always
gets ticket 0. CUDA promises no order of the blocks, so the GB10 fixes only the structure checked here. `emulator.json`
is the emulator's own schedule enumeration, not a GB10 golden. A change of the cluster scheduler that changes an
order's arrival order has to change that file on purpose.
