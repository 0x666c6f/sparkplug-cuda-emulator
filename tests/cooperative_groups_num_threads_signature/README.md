# Generic thread-group member signature

`cg_thread_group_num_threads_signature` checks the unevaluated type of
`&cooperative_groups::thread_group::num_threads`. The expected type is
`unsigned long long (thread_group::*)() const`. The wrong-return control
uses `unsigned int` and must fail the same static assertion.

CUDA 13.5.79 accepts the matching unevaluated member type and rejects the
wrong-return control. An evaluated device call on `sm_121a` reaches
`ptxas` with an unresolved extern, as confirmed by retained GB10 job 2669.
Job 2670 ran the corresponding `thread_group::size()` control successfully.
The emulator CTest checks the signature at compile time. The row carries
no runtime GB10 comparison.
