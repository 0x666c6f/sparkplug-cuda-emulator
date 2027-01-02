/* Deliberately wrong attribute offset: value cannot start past the object. */
#include <stddef.h>

#ifdef __cplusplus
#define EVAL12_STATIC_ASSERT static_assert
#else
#define EVAL12_STATIC_ASSERT _Static_assert
#endif

EVAL12_STATIC_ASSERT(
    offsetof(CUlaunchAttribute, value) == sizeof(CUlaunchAttribute) + 1,
    "wrong_attribute_offset");
