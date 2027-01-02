// SPDX-License-Identifier: Apache-2.0
// A system header whose macro writes an asm statement over several lines, so that GCC puts line markers inside it.
#pragma GCC system_header
#define SYS_ADD(d, a, b) asm volatile("add.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b))
__device__ inline unsigned sys_add(unsigned a, unsigned b, unsigned* where) {
  unsigned d;
  SYS_ADD(d,
          a,
          b); where[0] = __builtin_LINE();
  where[1] = __builtin_LINE();
  return d;
}
