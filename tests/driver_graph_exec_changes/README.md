# Changes of an executable graph

Spark A GB10 gate 1762 captured two identical 7,632-byte traces under CUDA 13.5.79. `cases.inc` has 26 changes of a set and 23 of a copy,
each through the Driver, the generic call and, if a graph can have such a node, `cuGraphExecUpdate`. Sets also go through the Runtime.

- A set or copy of one row can change its address and size, but stays one row. A set of rows can only change its address and value.
  A copy of rows cannot change at all.
- The types of memory of a copy stay. For the Runtime this is the kind, so a copy with `cudaMemcpyDefault` does not become one between devices.
- A refused change returns INVALID_VALUE (1) and the old parameters run.
- `cuGraphExecUpdate` returns GRAPH_EXEC_UPDATE_FAILURE (910) with PARAMETERS_CHANGED and the new node, also for a node of a graph inside,
  and leaves every node as it was.
- A node leads to the executable graph only while it is in the graph that this was made from. After `cuGraphDestroyNode` or
  `cuGraphDestroy` it returns 1. Nodes of a graph used for an update never lead to it.

The base took every change, also null addresses, and used nodes that were gone.
