/* Deliberate failures: an extra parameter and a wrong enum value. */
#ifndef EVAL15_NEGATIVE_INC
#define EVAL15_NEGATIVE_INC

typedef CUresult (CUDAAPI *Eval15WrongModuleLoadDataExSignature)(
    CUmodule *module, const void *image, unsigned int numOptions,
    CUjit_option *options, void **optionValues, int extraParameter);

#ifdef __cplusplus
static_assert(
    std::is_same<decltype(&cuModuleLoadDataEx), Eval15WrongModuleLoadDataExSignature>::value,
    "negative_control_signature");
#else
_Static_assert(
    __builtin_types_compatible_p(
        __typeof__(&cuModuleLoadDataEx), Eval15WrongModuleLoadDataExSignature),
    "negative_control_signature");
#endif

EVAL15_STATIC_ASSERT(CU_JIT_MAX_REGISTERS == 1, "negative_control_enum");

#endif
