# cluster_schedule_orders from a relocated install

The first schedule-order batch, `tests/cluster_schedule_orders` (#1440), had no relocated-install test; the later
batches each have one. `check.py` installs the build, moves the package, and builds the batch's 12 fixtures and its
`control.cpp` against the installed package alone. Each fixture links the same library as in the tree
(`cuda_emulator::races` for the 5 samples and split warps, else `cuda_emulator::cuda_emulator`).

Then, through that folder's unchanged `orders.py` and `gb10.json` (GB10 gates 2540 and 2543, 5 identical runs each):

- each fixture's `--capture` output has the GB10's SHA-256 under all 6 block and warp orders (the default,
  ascending/ascending, descending/descending, seeded:5/seeded:7, seeded:11/interleaved:3, descending/interleaved:1),
  with exit 0 and the same stderr;
- the control gives different winners between the orders, so the orders are seen;
- wrong-digest control: the histogram sample run under the reduce sample's name has to fail the comparison.

Nothing is captured again. Test: `cluster_schedule_orders_installed` (Release and Debug pass).
