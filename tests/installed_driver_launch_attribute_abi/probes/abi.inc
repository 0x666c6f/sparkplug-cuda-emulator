/* Shared C11/C++17 host ABI report for the Driver launch declarations. */
#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
#define EVAL12_ALIGNOF(type) alignof(type)
#else
#define EVAL12_ALIGNOF(type) _Alignof(type)
#endif

#define EVAL12_LAYOUT(type) \
  printf("%s.size=%zu\n", #type, (size_t)sizeof(type)); \
  printf("%s.align=%zu\n", #type, (size_t)EVAL12_ALIGNOF(type))
#define EVAL12_FIELD(type, field) \
  printf("%s.%s=%zu\n", #type, #field, (size_t)offsetof(type, field))

static void eval12_emit_layout(void) {
  EVAL12_LAYOUT(CUlaunchAttributeValue);
  EVAL12_FIELD(CUlaunchAttributeValue, accessPolicyWindow);
  EVAL12_FIELD(CUlaunchAttributeValue, cooperative);
  EVAL12_FIELD(CUlaunchAttributeValue, syncPolicy);
  EVAL12_FIELD(CUlaunchAttributeValue, clusterDim);
  EVAL12_FIELD(CUlaunchAttributeValue, priority);
  EVAL12_FIELD(CUlaunchAttributeValue, memSyncDomainMap);
  EVAL12_FIELD(CUlaunchAttributeValue, memSyncDomain);

  EVAL12_LAYOUT(CUlaunchAttribute);
  EVAL12_FIELD(CUlaunchAttribute, id);
  EVAL12_FIELD(CUlaunchAttribute, pad);
  EVAL12_FIELD(CUlaunchAttribute, value);

  EVAL12_LAYOUT(CUlaunchConfig);
  EVAL12_FIELD(CUlaunchConfig, gridDimX);
  EVAL12_FIELD(CUlaunchConfig, gridDimY);
  EVAL12_FIELD(CUlaunchConfig, gridDimZ);
  EVAL12_FIELD(CUlaunchConfig, blockDimX);
  EVAL12_FIELD(CUlaunchConfig, blockDimY);
  EVAL12_FIELD(CUlaunchConfig, blockDimZ);
  EVAL12_FIELD(CUlaunchConfig, sharedMemBytes);
  EVAL12_FIELD(CUlaunchConfig, hStream);
  EVAL12_FIELD(CUlaunchConfig, attrs);
  EVAL12_FIELD(CUlaunchConfig, numAttrs);
}

int main(void) {
  eval12_emit_layout();
  return ferror(stdout) ? 1 : 0;
}
