#include <cuda_runtime_api.h>
#include <cuda.h>
#include "api.inc"

int main(void) {
  eval15_emit_values();
  return ferror(stdout) ? 1 : 0;
}
