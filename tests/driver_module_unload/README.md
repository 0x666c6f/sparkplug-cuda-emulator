# What is left of a module after cuModuleUnload

[probe.cpp](probe.cpp) loads a PTX module with one kernel `k` and one global `g` (42), takes a function and the address of the global, unloads the module, and then uses what it kept. It also looks at what failing lookups write while the module is loaded, and at a second module of the same image. Each case runs in its own process, because a call with a stale handle might end it. One source builds with nvcc and with the emulator.

On a GB10 (gpuq job 2677, CUDA 13.5, driver 580.196.07, two identical runs, `gb10.txt`):

- **After the unload, every handle is invalid (400), and no process ends.** That covers the module for `cuModuleGetFunction`, `cuModuleGetGlobal`, `cuModuleGetFunctionCount` and a second `cuModuleUnload`. It also covers a function taken before, for `cuFuncGetAttribute`, `cuFuncGetModule`, `cuFuncGetName` and `cuLaunchKernel`. The old address of the global is not known any more: `cuPointerGetAttribute` returns 1.
- **`cuModuleGetGlobal` clears both its outputs when it fails.** It does so for an unloaded or null module (400) and for an unknown name (500). Either output may be null when it succeeds.
- **`cuModuleGetFunction` clears its output only for an unknown name (500) of a loaded module.** For an unloaded module (400) it leaves the output as it was.
- **Modules are independent.** A second module of the same image, loaded before or after the unload, keeps working with its own global.

**Emulator baseline on main:** 4 of the 16 lines differed, all about outputs written on failure.

**Not covered here:** the successful launch of a PTX kernel that `cuModuleLoadData` loaded, which is Frontier Kernel's PTX module work (EMU-PTX-MODULES-01). The probe only launches a function that was unloaded, which fails with 400 before anything runs.

`check.py` first checks the capture against independent rules. Each of these wrong models has to give another text:

- handles that outlive the unload;
- 400 for an unknown name;
- `cuModuleGetGlobal` keeping its outputs;
- `cuModuleGetFunction` keeping its output for an unknown name, or clearing it before the module is checked;
- the global's memory staying known;
- modules of one image sharing their lifetime.

Then `check.py` runs every case against a relocated install and compares the output byte for byte.
