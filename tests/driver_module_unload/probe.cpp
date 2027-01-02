// SPDX-License-Identifier: Apache-2.0
// What is left of a module after cuModuleUnload: its handle, a function and a global taken from it before, and a
// second module loaded from the same image. Each case runs in its own process (argument: the case name) and prints
// one line, so a case that ends the process shows as such. One source for nvcc and the emulator.
#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define OK(x) do { if (const int bad = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, bad); exit(2); } } while (0)

static const char kPtx[] =
    ".version 7.0\n.target sm_80\n.address_size 64\n"
    ".visible .global .align 4 .u32 g = 42;\n"
    ".visible .entry k()\n{\n .reg .u32 r;\n .reg .u64 a;\n mov.u64 a, g;\n mov.u32 r, 7;\n st.global.u32 [a], r;\n ret;\n}\n";

static CUmodule load() {
  CUmodule m = nullptr;
  OK(cuModuleLoadData(&m, kPtx));
  return m;
}
static int launch(CUfunction f) { return cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, nullptr); }
static unsigned read_global(CUmodule m) {
  CUdeviceptr p = 0;
  size_t n = 0;
  OK(cuModuleGetGlobal(&p, &n, m, "g"));
  unsigned v = 0;
  OK(cuMemcpyDtoH(&v, p, sizeof v));
  return v;
}

int main(int argc, char** argv) {
  const char* c = argc > 1 ? argv[1] : "";
  CUcontext ctx;
  OK(cuInit(0));
  OK(cuDevicePrimaryCtxRetain(&ctx, 0));
  OK(cuCtxSetCurrent(ctx));
  CUmodule a = load();
  CUfunction f = nullptr;
  OK(cuModuleGetFunction(&f, a, "k"));
  CUdeviceptr gp = 0;
  size_t gn = 0;
  OK(cuModuleGetGlobal(&gp, &gn, a, "g"));
  printf("%s", c);
  if (!strcmp(c, "before")) {  // the same calls while the module is loaded
    int v = -7;
    CUfunction g = nullptr;
    CUmodule m = nullptr;
    const char* name = nullptr;
    unsigned count = 99;
    const int r1 = cuModuleGetFunction(&g, a, "k");
    const int r2 = cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f);
    const int r3 = cuFuncGetModule(&m, f);
    const int r4 = cuFuncGetName(&name, f);
    const int r5 = cuModuleGetFunctionCount(&count, a);
    const unsigned value = read_global(a);
    printf(" %d %d%s %d %s %d %s %d %u %u %zu\n", r1, r2, v > 0 ? ":set" : ":kept", r3, m == a ? "same" : "other", r4,
           name ? name : "null", r5, count, value, gn);
    return 0;
  }
  // Failures while the module is loaded: what is written to the outputs?
  if (!strcmp(c, "loaded_unknown_global")) {
    CUdeviceptr p = 5;
    size_t n = 6;
    const int r = cuModuleGetGlobal(&p, &n, a, "no_such_global");
    printf(" %d %s %zu\n", r, p == 5 ? "kept" : p ? "set" : "null", n);
    return 0;
  }
  if (!strcmp(c, "loaded_unknown_function")) {
    CUfunction g = reinterpret_cast<CUfunction>(&argc);
    const int r = cuModuleGetFunction(&g, a, "no_such_kernel");
    printf(" %d %s\n", r, g == reinterpret_cast<CUfunction>(&argc) ? "kept" : g ? "set" : "null");
    return 0;
  }
  if (!strcmp(c, "null_module_global")) {
    CUdeviceptr p = 5;
    size_t n = 6;
    const int r = cuModuleGetGlobal(&p, &n, nullptr, "g");
    printf(" %d %s %zu\n", r, p == 5 ? "kept" : p ? "set" : "null", n);
    return 0;
  }
  if (!strcmp(c, "loaded_global_only_size")) {  // one output may be null
    size_t n = 6;
    const int r1 = cuModuleGetGlobal(nullptr, &n, a, "g");
    CUdeviceptr p = 5;
    const int r2 = cuModuleGetGlobal(&p, nullptr, a, "g");
    printf(" %d %zu %d %s\n", r1, n, r2, p == gp ? "same" : p == 5 ? "kept" : "other");
    return 0;
  }
  CUmodule other = nullptr;
  CUfunction other_f = nullptr;
  if (!strcmp(c, "other_module")) {  // a second module of the same image, loaded before the unload of the first
    other = load();
    OK(cuModuleGetFunction(&other_f, other, "k"));
  }
  OK(cuModuleUnload(a));
  if (!strcmp(c, "other_module")) {
    int v = -7;
    const int r = cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, other_f);
    CUmodule m = nullptr;
    const int r2 = cuFuncGetModule(&m, other_f);
    printf(" %u %d%s %d %s\n", read_global(other), r, v > 0 ? ":set" : ":kept", r2, m == other ? "same" : "other");
    OK(cuModuleUnload(other));
  } else if (!strcmp(c, "get_function")) {
    CUfunction g = reinterpret_cast<CUfunction>(&argc);
    const int r = cuModuleGetFunction(&g, a, "k");
    printf(" %d %s\n", r, g == reinterpret_cast<CUfunction>(&argc) ? "kept" : g ? "set" : "null");
  } else if (!strcmp(c, "get_global")) {
    CUdeviceptr p = 5;
    size_t n = 6;
    const int r = cuModuleGetGlobal(&p, &n, a, "g");
    printf(" %d %s %zu\n", r, p == 5 ? "kept" : p ? "set" : "null", n);
  } else if (!strcmp(c, "unload_again")) {
    printf(" %d\n", static_cast<int>(cuModuleUnload(a)));
  } else if (!strcmp(c, "function_count")) {
    unsigned count = 99;
    const int r = cuModuleGetFunctionCount(&count, a);
    printf(" %d %u\n", r, count);
  } else if (!strcmp(c, "func_attribute")) {
    int v = -7;
    const int r = cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f);
    printf(" %d %s\n", r, v == -7 ? "kept" : "set");
  } else if (!strcmp(c, "func_module")) {
    CUmodule m = reinterpret_cast<CUmodule>(&argc);
    const int r = cuFuncGetModule(&m, f);
    printf(" %d %s\n", r, m == reinterpret_cast<CUmodule>(&argc) ? "kept" : m == a ? "same" : "other");
  } else if (!strcmp(c, "func_name")) {
    const char* name = "kept";
    const int r = cuFuncGetName(&name, f);
    printf(" %d %s\n", r, name ? name : "null");
  } else if (!strcmp(c, "launch")) {
    const int r = launch(f);
    const int s = cuCtxSynchronize();
    printf(" %d %d\n", r, s);
  } else if (!strcmp(c, "global_pointer")) {
    CUcontext owner = reinterpret_cast<CUcontext>(&argc);
    const int r = cuPointerGetAttribute(&owner, CU_POINTER_ATTRIBUTE_CONTEXT, gp);
    printf(" %d %s\n", r, owner == reinterpret_cast<CUcontext>(&argc) ? "kept" : owner == ctx ? "ctx" : "other");
  } else if (!strcmp(c, "second")) {  // a module loaded after the unload works, with its own global
    CUmodule b = load();
    CUfunction h = nullptr;
    OK(cuModuleGetFunction(&h, b, "k"));
    int v = -7;
    const int r = cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, h);
    printf(" %u %d%s\n", read_global(b), r, v > 0 ? ":set" : ":kept");
    OK(cuModuleUnload(b));
  } else {
    printf(" unknown\n");
  }
  return 0;
}
