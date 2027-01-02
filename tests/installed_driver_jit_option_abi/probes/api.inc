/* Shared C11/C++17 JIT option and signature checks; no driver calls are made. */
#ifndef EVAL15_API_INC
#define EVAL15_API_INC

#include <stdio.h>

#ifdef __cplusplus
#include <type_traits>
#define EVAL15_STATIC_ASSERT(condition, message) static_assert((condition), message)
#define EVAL15_SIGNATURE_CHECK(function, signature) \
  static_assert(std::is_same<decltype(&function), signature>::value, #function "_signature")
#else
#define EVAL15_STATIC_ASSERT(condition, message) _Static_assert((condition), message)
#define EVAL15_SIGNATURE_CHECK(function, signature) \
  _Static_assert(__builtin_types_compatible_p(__typeof__(&function), signature), #function "_signature")
#endif

typedef CUresult (CUDAAPI *Eval15ModuleLoadDataExSignature)(
    CUmodule *module, const void *image, unsigned int numOptions,
    CUjit_option *options, void **optionValues);
typedef CUresult (CUDAAPI *Eval15LinkCreateSignature)(
    unsigned int numOptions, CUjit_option *options, void **optionValues,
    CUlinkState *stateOut);

EVAL15_SIGNATURE_CHECK(cuModuleLoadDataEx, Eval15ModuleLoadDataExSignature);
EVAL15_SIGNATURE_CHECK(cuLinkCreate, Eval15LinkCreateSignature);

#define EVAL15_VALUE(name, expected) \
  EVAL15_STATIC_ASSERT((name) == (expected), #name "_value"); \
  printf("%s=%d\n", #name, (int)(name))

static void eval15_emit_values(void) {
  EVAL15_VALUE(CU_JIT_MAX_REGISTERS, 0);
  EVAL15_VALUE(CU_JIT_THREADS_PER_BLOCK, 1);
  EVAL15_VALUE(CU_JIT_WALL_TIME, 2);
  EVAL15_VALUE(CU_JIT_INFO_LOG_BUFFER, 3);
  EVAL15_VALUE(CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES, 4);
  EVAL15_VALUE(CU_JIT_ERROR_LOG_BUFFER, 5);
  EVAL15_VALUE(CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, 6);
  EVAL15_VALUE(CU_JIT_OPTIMIZATION_LEVEL, 7);
  EVAL15_VALUE(CU_JIT_TARGET_FROM_CUCONTEXT, 8);
  EVAL15_VALUE(CU_JIT_TARGET, 9);
  EVAL15_VALUE(CU_JIT_FALLBACK_STRATEGY, 10);
  EVAL15_VALUE(CU_JIT_GENERATE_DEBUG_INFO, 11);
  EVAL15_VALUE(CU_JIT_LOG_VERBOSE, 12);
  EVAL15_VALUE(CU_JIT_GENERATE_LINE_INFO, 13);
  EVAL15_VALUE(CU_JIT_CACHE_MODE, 14);
  EVAL15_VALUE(CU_JIT_NEW_SM3X_OPT, 15);
  EVAL15_VALUE(CU_JIT_FAST_COMPILE, 16);
  EVAL15_VALUE(CU_JIT_GLOBAL_SYMBOL_NAMES, 17);
  EVAL15_VALUE(CU_JIT_GLOBAL_SYMBOL_ADDRESSES, 18);
  EVAL15_VALUE(CU_JIT_GLOBAL_SYMBOL_COUNT, 19);
  EVAL15_VALUE(CU_JIT_LTO, 20);
  EVAL15_VALUE(CU_JIT_FTZ, 21);
  EVAL15_VALUE(CU_JIT_PREC_DIV, 22);
  EVAL15_VALUE(CU_JIT_PREC_SQRT, 23);
  EVAL15_VALUE(CU_JIT_FMA, 24);
  EVAL15_VALUE(CU_JIT_REFERENCED_KERNEL_NAMES, 25);
  EVAL15_VALUE(CU_JIT_REFERENCED_KERNEL_COUNT, 26);
  EVAL15_VALUE(CU_JIT_REFERENCED_VARIABLE_NAMES, 27);
  EVAL15_VALUE(CU_JIT_REFERENCED_VARIABLE_COUNT, 28);
  EVAL15_VALUE(CU_JIT_OPTIMIZE_UNUSED_DEVICE_VARIABLES, 29);
  EVAL15_VALUE(CU_JIT_POSITION_INDEPENDENT_CODE, 30);
  EVAL15_VALUE(CU_JIT_MIN_CTA_PER_SM, 31);
  EVAL15_VALUE(CU_JIT_MAX_THREADS_PER_BLOCK, 32);
  EVAL15_VALUE(CU_JIT_OVERRIDE_DIRECTIVE_VALUES, 33);
  EVAL15_VALUE(CU_JIT_SPLIT_COMPILE, 34);
  EVAL15_VALUE(CU_JIT_BINARY_LOADER_THREAD_COUNT, 35);
  EVAL15_VALUE(CU_JIT_NUM_OPTIONS, 36);
  printf("cuModuleLoadDataEx.signature=match\n");
  printf("cuLinkCreate.signature=match\n");
}

#endif
