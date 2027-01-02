#include <cuda.h>
#include <cuda_runtime_api.h>
#include "api.inc"

int main() {
  eval15_emit_values();
  return ferror(stdout) ? 1 : 0;
}
