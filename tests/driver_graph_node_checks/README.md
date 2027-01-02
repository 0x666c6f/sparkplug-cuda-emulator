# Sets and copies that go into a graph

Spark A GB10 gate 1764 captured two identical 12,863-byte traces under CUDA 13.5.79. `cases.inc` has 38 sets, 32 Driver copies and 39
Runtime copies. Each becomes a new node and a change of a node that is there, and runs when it is accepted.

- A null address, a size of 0, a pitch below the row, an odd address, an unknown type of memory, or an end past the allocation return
  INVALID_VALUE (1) at once. The output and the old parameters stay as they are.
- A set of one row ignores its pitch. A copy of one row does not.
- The Runtime looks at the size, the kind (21), and then the pointer (1) and pitch (12) of the source and of the destination.
- The kind of a Runtime copy gives the types of memory that the Driver reports, whatever the pointers are. A 1D copy has pitch 0.
- A value too large for its element is spread over four bytes with OR: bytes of 300 are `2c 2d 2d 2d`, not `2c 2c 2c 2c`.

The base took all of these, except for a wrong element size, and failed at the launch or did nothing.

Not here: rows of a set with a value that is too large and a width that is no multiple of four bytes, where GB10 has another pattern for
some rows; sizes that wrap around the address space, which GB10 takes and then faults on, and which are refused here; and CUDA arrays.
