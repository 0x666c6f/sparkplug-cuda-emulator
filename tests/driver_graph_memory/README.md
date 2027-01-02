# Memory that a graph allocates

Spark A GB10 gate 1575 captured two identical 3,741-byte traces under CUDA 13.5.79 for fifteen scenarios, 184 steps. `scenarios.inc` has the
steps. The probe runs them, and `check.py` has its own model of the rules and runs the same steps on it.

- An allocation node gives an address at once. There is memory at it only from a launch to a free, by the program or by a free node.
- The address stays for the next launch as long as the graph or an executable graph is there. Memory in use outlives both.
- A launch over memory that is still in use returns INVALID_VALUE (1) and runs nothing. With AUTO_FREE_ON_LAUNCH the launch frees it first.
- A graph frees an address once. It can be the memory of another graph, which then has to be in use at the launch.
- A graph with such nodes has one executable graph at a time, and cannot be cloned, be a child, or lose nodes or dependencies (801).

The base made the memory with the node and gave its storage back at the first free. The next launch wrote to storage that was no longer
its own: the probe crashes there.

Not here: the counters of `cuDeviceGetGraphMemAttribute`. GB10 counts blocks of 32 MiB and gives them back later, here they are the exact
sizes. A copy or set at an address without memory stops the process on GB10 and is not caught here.
