R"(lifetime        graph0 size0 free0 exec0:0 size0 used launch0 value size0 read0 used zero launch0 value free0 size0 free0 launch0 value free_async0 size0 launch0 free0
one_executable  graph0 exec0:0 exec1:0 drop_exec0 exec1:0 launch1 drop_exec1 size0 read0 exec2:0 zero launch2 value free0 launch2 value
graph_goes      graph0 exec0:0 drop_graph0 launch0 value read0 free0 launch0 read0 drop_exec0 size0 read0 free0 size0 free0
never_launched  graph0 exec0:0 drop_exec0 drop_graph0 size0 free0
own_free        graph0 free_node0:0 free_node0:0 exec0:0 launch0 value size0 zero launch0 value free0 exec1:0 drop_exec0 exec1:0 launch1
wrong_free      graph0 free_plain0 free_inner0:0 free_null0 exec0:0 launch0 free0
other_free      graph0 empty1 free_node1:0 exec0:0 exec1:1 exec2:1 launch1 launch0 launch1 size0 launch1 launch0 launch1 launch0 free0
auto_free       graph0 auto0:0 launch0 launch0 value read0 free0 free0 launch0 launch0 drop_exec0 size0 read0 free0
auto_other      graph0 empty1 free_node1:0 auto0:0 exec1:1 launch0 launch1 launch0 launch0 free0 launch1
two             two0 exec0:0 launch0 size0 size8 free0 zero launch0 value free8 launch0 value free0 free8
fixed           graph0 clone0 child0 drop_node0 drop_edge0 exec0:0 launch0 value free0
fixed_free      empty1 graph0 free_node1:0 clone1 child1 drop_node1
live_replaced   graph0 exec0:0 launch0 drop_exec0 exec1:0 zero launch1 value free0 launch1 value drop_graph0 drop_exec1 read0 free0
capture         record0 size0 free0 exec0:0 launch0 value read0 launch0 free0 launch0 free0
capture_free    record_free0 exec0:0 launch0 value size0 launch0 free0)"
