#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static_assert(sizeof(dim3) == 3 * sizeof(unsigned int));
#ifdef CUDA_EMU_ENABLE_VECTORS
static_assert(dim3(uint3{2, 3, 5}).z == 5);
#endif

#define CHECK(cond)                                                                           \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                         \
      exit(1);                                                                                \
    }                                                                                         \
  } while (0)

static const char* kPtx1 =
    ".version 8.5\n"
    ".target sm_121\n"
    ".address_size 64\n"
    ".visible .global .align 4 .u32 g_linked[4] = { 0x10203040, 0x50607080, 0x90A0B0C0, 0xD0E0F000 };\n"
    ".visible .entry k_occ(\n"
    "    .param .u64 p_out,\n"
    "    .param .u32 p_n\n"
    ")\n"
    "{\n"
    "    ret;\n"
    "}\n";

static const char* kPtx2 =
    ".version 8.5\n"
    ".target sm_121\n"
    ".address_size 64\n"
    ".visible .entry k_aux(\n"
    "    .param .f32 p_val\n"
    ")\n"
    "{\n"
    "    ret;\n"
    "}\n";

static void dummy_kern(int*) {}
static size_t CUDA_CB b2d_zero(int) { return 0; }
static size_t CUDA_CB b2d_4k(int) { return 4096; }

int main() {
  /* 1. Pre-init */
  CUlinkState ls0 = nullptr;
  int nb0 = -1;
  CHECK(cuLinkCreate(0, nullptr, nullptr, &ls0) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb0, nullptr, 128, 0) == CUDA_ERROR_NOT_INITIALIZED);

  CHECK(cuInit(0) == CUDA_SUCCESS);
  CHECK(cudaSetDevice(0) == cudaSuccess);
  CHECK(cudaFree(nullptr) == cudaSuccess);

  /* 2. Driver JIT Linker (cuLinkCreate/AddData/AddFile/Complete/Destroy) */
  char ptx2_path[128];
  snprintf(ptx2_path, sizeof(ptx2_path), "/tmp/cuda_emu_check_p9_%d.ptx", static_cast<int>(getpid()));
  FILE* fp = fopen(ptx2_path, "wb");
  CHECK(fp != nullptr);
  fwrite(kPtx2, 1, strlen(kPtx2), fp);
  fclose(fp);

  CUlinkState ls = nullptr;
  CHECK(cuLinkCreate(0, nullptr, nullptr, &ls) == CUDA_SUCCESS && ls != nullptr);
  CHECK(cuLinkAddFile(ls, CU_JIT_INPUT_PTX, "/nonexistent_p9.ptx", 0, nullptr, nullptr) == CUDA_ERROR_FILE_NOT_FOUND);
  CHECK(cuLinkAddData(ls, CU_JIT_INPUT_CUBIN, const_cast<char*>("BAD"), 3, "bad", 0, nullptr, nullptr) == CUDA_ERROR_INVALID_IMAGE);
  CHECK(cuLinkAddData(ls, CU_JIT_INPUT_PTX, const_cast<char*>(kPtx1), strlen(kPtx1) + 1, "u1.ptx", 0, nullptr, nullptr) == CUDA_SUCCESS);
  CHECK(cuLinkAddFile(ls, CU_JIT_INPUT_PTX, ptx2_path, 0, nullptr, nullptr) == CUDA_SUCCESS);
  void* cubin = nullptr;
  size_t cubin_sz = 0;
  CHECK(cuLinkComplete(ls, &cubin, &cubin_sz) == CUDA_SUCCESS && cubin != nullptr && cubin_sz > 0);
  CUmodule mod = nullptr;
  CHECK(cuModuleLoadData(&mod, cubin) == CUDA_SUCCESS && mod != nullptr);
  CHECK(cuLinkDestroy(ls) == CUDA_SUCCESS);
  CHECK(cuLinkDestroy(ls) == CUDA_ERROR_INVALID_HANDLE);
  remove(ptx2_path);

  /* 3. Driver cuFunc* (all 12 APIs, incl. CUDA 13.5 cuFuncGetParamCount + legacy SetBlockShape/SharedSize) */
  CUfunction fn = nullptr, fn_aux = nullptr;
  CHECK(cuModuleGetFunction(&fn, mod, "k_occ") == CUDA_SUCCESS);
  CHECK(cuModuleGetFunction(&fn_aux, mod, "k_aux") == CUDA_SUCCESS);
  CUmodule fmod = nullptr;
  CHECK(cuFuncGetModule(&fmod, fn) == CUDA_SUCCESS && fmod == mod);
  const char* fname = nullptr;
  CHECK(cuFuncGetName(&fname, fn) == CUDA_SUCCESS && strcmp(fname, "k_occ") == 0);
  CUfunctionLoadingState fstate = CU_FUNCTION_LOADING_STATE_UNLOADED;
  CHECK(cuFuncIsLoaded(&fstate, fn) == CUDA_SUCCESS && fstate == CU_FUNCTION_LOADING_STATE_LOADED);
  CHECK(cuFuncLoad(fn) == CUDA_SUCCESS);
  size_t pcnt = 0;
  CHECK(cuFuncGetParamCount(fn, &pcnt) == CUDA_SUCCESS && pcnt == 2);
  CHECK(cuFuncGetParamCount(fn_aux, &pcnt) == CUDA_SUCCESS && pcnt == 1);
  size_t off = 0, sz = 0;
  CHECK(cuFuncGetParamInfo(fn, 0, &off, &sz) == CUDA_SUCCESS && off == 0 && sz == 8);
  CHECK(cuFuncGetParamInfo(fn, 1, &off, &sz) == CUDA_SUCCESS && off == 8 && sz == 4);
  CHECK(cuFuncGetParamInfo(fn, 2, &off, &sz) == CUDA_ERROR_INVALID_VALUE);
  int val = 0;
  CHECK(cuFuncGetAttribute(&val, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn) == CUDA_SUCCESS && val == 1024);
  CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536) == CUDA_SUCCESS);
  CHECK(cuFuncGetAttribute(&val, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn) == CUDA_SUCCESS && val == 65536);
  CHECK(cuFuncSetCacheConfig(fn, CU_FUNC_CACHE_PREFER_SHARED) == CUDA_SUCCESS);
  CHECK(cuFuncSetSharedMemConfig(fn, CU_SHARED_MEM_CONFIG_FOUR_BYTE_BANK_SIZE) == CUDA_SUCCESS);
  CHECK(cuFuncSetBlockShape(fn, 32, 4, 1) == CUDA_SUCCESS);
  CHECK(cuFuncSetBlockShape(fn, 1025, 1, 1) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuFuncSetSharedSize(fn, 4096u) == CUDA_SUCCESS);
  CHECK(cuFuncSetSharedSize(fn, 200000u) == CUDA_ERROR_INVALID_VALUE);

  /* 4. Driver cuOccupancy* (all 7 APIs) */
  int nb = -1;
  CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, 128, 0) == CUDA_SUCCESS && nb == 12);
  CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, 256, 0) == CUDA_SUCCESS && nb == 6);
  CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, 1024, 0) == CUDA_SUCCESS && nb == 1);
  CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, 2048, 0) == CUDA_SUCCESS && nb == 0);
  CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, 0, 0) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&nb, fn, 256, 0, CU_OCCUPANCY_DISABLE_CACHING_OVERRIDE) == CUDA_SUCCESS && nb == 6);
  CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&nb, fn, 256, 0, 99u) == CUDA_ERROR_INVALID_VALUE);
  int mg = 0, bs = 0;
  CHECK(cuOccupancyMaxPotentialBlockSize(&mg, &bs, fn, b2d_zero, 0, 0) == CUDA_SUCCESS && mg == 96 && bs == 768);
  CHECK(cuOccupancyMaxPotentialBlockSizeWithFlags(&mg, &bs, fn, b2d_4k, 0, 256, CU_OCCUPANCY_DEFAULT) == CUDA_SUCCESS && mg == 288 && bs == 256);
  size_t avail = 0;
  CHECK(cuOccupancyAvailableDynamicSMemPerBlock(&avail, fn, 1, 256) == CUDA_SUCCESS && avail == 65536);
  CUlaunchConfig lcfg = {};
  lcfg.gridDimX = 8; lcfg.gridDimY = 1; lcfg.gridDimZ = 1;
  lcfg.blockDimX = 128; lcfg.blockDimY = 1; lcfg.blockDimZ = 1;
  int pcl = -1, acl = -1;
  CHECK(cuOccupancyMaxPotentialClusterSize(&pcl, fn, &lcfg) == CUDA_SUCCESS && pcl == 8);
  CHECK(cuOccupancyMaxActiveClusters(&acl, fn, &lcfg) == CUDA_SUCCESS && acl == 0);

  /* 5. Driver + Runtime Graph Kernel Nodes (7 + 5) */
  CUgraph dg = nullptr;
  CHECK(cuGraphCreate(&dg, 0) == CUDA_SUCCESS);
  CUDA_KERNEL_NODE_PARAMS knp = {};
  knp.func = fn; knp.gridDimX = 2; knp.gridDimY = 1; knp.gridDimZ = 1;
  knp.blockDimX = 64; knp.blockDimY = 1; knp.blockDimZ = 1;
  CUgraphNode dn = nullptr, dn2 = nullptr;
  CHECK(cuGraphAddKernelNode(&dn, dg, nullptr, 0, &knp) == CUDA_SUCCESS);
  CUDA_KERNEL_NODE_PARAMS knp_out = {};
  CHECK(cuGraphKernelNodeGetParams(dn, &knp_out) == CUDA_SUCCESS && knp_out.gridDimX == 2 && knp_out.blockDimX == 64);
  knp.blockDimX = 128;
  CHECK(cuGraphKernelNodeSetParams(dn, &knp) == CUDA_SUCCESS);
  CUkernelNodeAttrValue av = {}, av_out = {};
  av.priority = -2;
  CHECK(cuGraphKernelNodeSetAttribute(dn, CU_LAUNCH_ATTRIBUTE_PRIORITY, &av) == CUDA_SUCCESS);
  CHECK(cuGraphKernelNodeGetAttribute(dn, CU_LAUNCH_ATTRIBUTE_PRIORITY, &av_out) == CUDA_SUCCESS && av_out.priority == -2);
  CHECK(cuGraphAddKernelNode(&dn2, dg, &dn, 1, &knp) == CUDA_SUCCESS);
  CHECK(cuGraphKernelNodeCopyAttributes(dn2, dn) == CUDA_SUCCESS);
  av_out.priority = 0;
  CHECK(cuGraphKernelNodeGetAttribute(dn2, CU_LAUNCH_ATTRIBUTE_PRIORITY, &av_out) == CUDA_SUCCESS && av_out.priority == -2);
  CUgraphExec dge = nullptr;
  CHECK(cuGraphInstantiate(&dge, dg, 0) == CUDA_SUCCESS);
  knp.blockDimX = 256;
  CHECK(cuGraphExecKernelNodeSetParams(dge, dn, &knp) == CUDA_SUCCESS);
  CHECK(cuGraphExecDestroy(dge) == CUDA_SUCCESS);
  CHECK(cuGraphDestroy(dg) == CUDA_SUCCESS);

  cudaGraph_t rg = nullptr;
  CHECK(cudaGraphCreate(&rg, 0) == cudaSuccess);
  cudaKernelNodeParams rknp = {};
  rknp.func = reinterpret_cast<void*>(dummy_kern);
  rknp.gridDim = dim3(3, 1, 1);
  rknp.blockDim = dim3(32, 1, 1);
  cudaGraphNode_t rn = nullptr, rn2 = nullptr;
  CHECK(cudaGraphAddKernelNode(&rn, rg, nullptr, 0, &rknp) == cudaSuccess);
  cudaKernelNodeParams rknp_out = {};
  CHECK(cudaGraphKernelNodeGetParams(rn, &rknp_out) == cudaSuccess && rknp_out.gridDim.x == 3 && rknp_out.blockDim.x == 32);
  rknp.blockDim = dim3(64, 1, 1);
  CHECK(cudaGraphKernelNodeSetParams(rn, &rknp) == cudaSuccess);
  CHECK(cudaGraphKernelNodeGetParams(rn, &rknp_out) == cudaSuccess && rknp_out.blockDim.x == 64);
  CUkernelNodeAttrValue rav = {}, rav_out = {};
  rav.priority = -1;
  CHECK(cuGraphKernelNodeSetAttribute(rn, CU_LAUNCH_ATTRIBUTE_PRIORITY, &rav) == CUDA_SUCCESS);
  CHECK(cuGraphKernelNodeGetAttribute(rn, CU_LAUNCH_ATTRIBUTE_PRIORITY, &rav_out) == CUDA_SUCCESS && rav_out.priority == -1);
  CHECK(cudaGraphAddKernelNode(&rn2, rg, &rn, 1, &rknp) == cudaSuccess);
  CHECK(cudaGraphKernelNodeCopyAttributes(rn2, rn) == cudaSuccess);
  rav_out.priority = 0;
  CHECK(cuGraphKernelNodeGetAttribute(rn2, CU_LAUNCH_ATTRIBUTE_PRIORITY, &rav_out) == CUDA_SUCCESS && rav_out.priority == -1);
  cudaGraphExec_t rge = nullptr;
  CHECK(cudaGraphInstantiate(&rge, rg, 0) == cudaSuccess);
  rknp.blockDim = dim3(128, 1, 1);
  CHECK(cudaGraphExecKernelNodeSetParams(rge, rn, &rknp) == cudaSuccess);
  CHECK(cudaGraphExecDestroy(rge) == cudaSuccess);
  CHECK(cudaGraphDestroy(rg) == cudaSuccess);

  /* 6. Versioned Driver entry-point lookup. */
  const char* syms13000[] = {
      "cuLinkCreate", "cuLinkCreate_v2", "cuLinkAddData", "cuLinkAddData_v2",
      "cuLinkAddFile", "cuLinkAddFile_v2", "cuLinkComplete", "cuLinkDestroy",
      "cuFuncGetAttribute", "cuFuncSetAttribute", "cuFuncSetCacheConfig", "cuFuncSetSharedMemConfig",
      "cuFuncGetModule", "cuFuncGetName", "cuFuncGetParamInfo", "cuFuncIsLoaded",
      "cuFuncLoad", "cuFuncSetBlockShape", "cuFuncSetSharedSize",
      "cuOccupancyMaxActiveBlocksPerMultiprocessor", "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags",
      "cuOccupancyMaxPotentialBlockSize", "cuOccupancyMaxPotentialBlockSizeWithFlags",
      "cuOccupancyAvailableDynamicSMemPerBlock", "cuOccupancyMaxPotentialClusterSize", "cuOccupancyMaxActiveClusters",
      "cuGraphKernelNodeCopyAttributes", "cuGraphKernelNodeGetAttribute", "cuGraphKernelNodeSetAttribute",
  };
  for (size_t i = 0; i < sizeof(syms13000) / sizeof(syms13000[0]); ++i) {
    void* p = nullptr;
    CUdriverProcAddressQueryResult st = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CHECK(cuGetProcAddress_v2(syms13000[i], &p, 13000, 0, &st) == CUDA_SUCCESS);
    CHECK(st == CU_GET_PROC_ADDRESS_SUCCESS && p != nullptr);
  }
  // The _v2 exports are linkable, but Driver lookup uses the unsuffixed names.
  const struct {
    const char* canonical;
    const char* export_name;
    void* fn;
  } kernel_nodes[] = {
      {"cuGraphAddKernelNode", "cuGraphAddKernelNode_v2", reinterpret_cast<void*>(&cuGraphAddKernelNode_v2)},
      {"cuGraphKernelNodeGetParams", "cuGraphKernelNodeGetParams_v2", reinterpret_cast<void*>(&cuGraphKernelNodeGetParams_v2)},
      {"cuGraphKernelNodeSetParams", "cuGraphKernelNodeSetParams_v2", reinterpret_cast<void*>(&cuGraphKernelNodeSetParams_v2)},
      {"cuGraphExecKernelNodeSetParams", "cuGraphExecKernelNodeSetParams_v2", reinterpret_cast<void*>(&cuGraphExecKernelNodeSetParams_v2)},
  };
  for (const auto& entry : kernel_nodes) {
    void* p = nullptr;
    auto status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CHECK(cuGetProcAddress_v2(entry.canonical, &p, 13000, 0, &status) == CUDA_SUCCESS);
    CHECK(status == CU_GET_PROC_ADDRESS_SUCCESS && p == entry.fn);
    CHECK(cuGetProcAddress_v2(entry.export_name, &p, 13000, 0, &status) == CUDA_SUCCESS);
    CHECK(status == CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND && p == nullptr);
  }
  void* pfc = nullptr;
  CUdriverProcAddressQueryResult stfc = CU_GET_PROC_ADDRESS_SUCCESS;
  CHECK(cuGetProcAddress_v2("cuFuncGetParamCount", &pfc, 13000, 0, &stfc) == CUDA_SUCCESS);
  CHECK(stfc == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT && pfc == nullptr);
  CHECK(cuGetProcAddress_v2("cuFuncGetParamCount", &pfc, 13050, 0, &stfc) == CUDA_SUCCESS);
  CHECK(stfc == CU_GET_PROC_ADDRESS_SUCCESS && pfc == reinterpret_cast<void*>(&cuFuncGetParamCount));

  CHECK(cuModuleUnload(mod) == CUDA_SUCCESS);
  printf("check_func_link_occ: PASS\n");
  return 0;
}
