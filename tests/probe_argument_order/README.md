# The order of a probe's arguments

C++ does not define the order in which a function's arguments are evaluated. GCC for aarch64, which builds the GB10 captures, evaluates them left to right. GCC for x86-64 evaluates them right to left. A probe line such as `printf("%d %d", first(), second())`, or `show(cudaChooseDevice(&d, &p), d)`, can therefore print a different line on the hosted x86 runner than the GB10 capture. This happened three times (x86 Release jobs 164114923534, 164115020944 and 164123000627):

- `driver_synchronous_copy_capture` synchronized the context before the capture ended.
- `runtime_choose_device` printed the device before `cudaChooseDevice` wrote it.
- `driver_vmm_host_memory` ran four writes last to first.

`check.py` reads every `.cpp` and `.cu` probe in the lane 6 driver and runtime folders listed in `folders.txt`. It refuses a call with two or more arguments that each call something with an effect. It also refuses a call where one argument passes `&x` to a call and another argument reads `x`. Lambdas, and the read-only helpers in `PURE` and `PURE_MEMBERS`, do not count as effects. The fix is one statement per call, in source order.

`exempt.json` lists the 10 statements on main that do this but do not depend on the order. For each one, the probe with exactly those calls rewritten to run right to left still matched its `gb10.txt`, both on a GB10 (gpuq job 2512) and on the emulator. An entry whose statement is gone, or has changed, is refused as stale, so a changed line has to be measured again.

**Self-test.** The three statements that failed on x86 have to be refused. So does `driver_context_lifetime`'s reset line, which prints `A B` left to right and `A A` right to left on a GB10 (gpuq job 2514). Their sequenced forms, and two lambdas in one call, have to be accepted.

Folders of other lanes are not read here. A new lane 6 folder is added to `folders.txt` in the same PR.
