// SPDX-License-Identifier: Apache-2.0
// What a GB10 does with the st.async and red.async to global memory that ptxas 13.5 takes for an sm_121a, and with red as a control. One process a case:
//   ptxas_probe          the number of cases
//   ptxas_probe N        case N: memory 0x8012f0f5 0x92345678, value 0x00000f3c (0x8000000100000f3c), the error and the eight bytes at the place
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
__global__ void k0(unsigned* p, unsigned v) { asm volatile("red.async.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k1(unsigned* p, unsigned v) { asm volatile("red.async.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k2(unsigned* p, unsigned v) { asm volatile("red.async.relaxed.gpu.global.min.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k3(unsigned* p, unsigned v) { asm volatile("red.async.relaxed.gpu.global.min.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k4(unsigned* p, unsigned v) { asm volatile("red.async.relaxed.gpu.global.max.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k5(unsigned* p, unsigned v) { asm volatile("red.async.relaxed.gpu.global.max.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k6(unsigned* p, unsigned v) { asm volatile("red.async.relaxed.gpu.global.inc.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k7(unsigned* p, unsigned v) { asm volatile("red.async.relaxed.gpu.global.dec.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k8(unsigned* p, unsigned v) { asm volatile("red.async.relaxed.gpu.global.and.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k9(unsigned* p, unsigned v) { asm volatile("red.async.relaxed.gpu.global.or.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k10(unsigned* p, unsigned v) { asm volatile("red.async.relaxed.gpu.global.xor.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k11(unsigned long long* p, unsigned long long v) { asm volatile("red.async.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k12(unsigned long long* p, unsigned long long v) { asm volatile("red.async.relaxed.gpu.global.add.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k13(unsigned* p, unsigned v) { asm volatile("red.async.release.sys.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k14(unsigned* p, unsigned v) { asm volatile("red.async.release.sys.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k15(unsigned* p, unsigned v) { asm volatile("red.async.release.sys.global.min.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k16(unsigned* p, unsigned v) { asm volatile("red.async.release.sys.global.min.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k17(unsigned* p, unsigned v) { asm volatile("red.async.release.sys.global.max.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k18(unsigned* p, unsigned v) { asm volatile("red.async.release.sys.global.max.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k19(unsigned* p, unsigned v) { asm volatile("red.async.release.sys.global.inc.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k20(unsigned* p, unsigned v) { asm volatile("red.async.release.sys.global.dec.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k21(unsigned* p, unsigned v) { asm volatile("red.async.release.sys.global.and.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k22(unsigned* p, unsigned v) { asm volatile("red.async.release.sys.global.or.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k23(unsigned* p, unsigned v) { asm volatile("red.async.release.sys.global.xor.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k24(unsigned long long* p, unsigned long long v) { asm volatile("red.async.release.sys.global.add.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k25(unsigned long long* p, unsigned long long v) { asm volatile("red.async.release.sys.global.add.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k26(unsigned* p, unsigned v) { asm volatile("red.async.mmio.release.sys.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k27(unsigned* p, unsigned v) { asm volatile("red.async.mmio.release.sys.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k28(unsigned* p, unsigned v) { asm volatile("red.async.mmio.release.sys.global.min.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k29(unsigned* p, unsigned v) { asm volatile("red.async.mmio.release.sys.global.min.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k30(unsigned* p, unsigned v) { asm volatile("red.async.mmio.release.sys.global.max.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k31(unsigned* p, unsigned v) { asm volatile("red.async.mmio.release.sys.global.max.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k32(unsigned* p, unsigned v) { asm volatile("red.async.mmio.release.sys.global.inc.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k33(unsigned* p, unsigned v) { asm volatile("red.async.mmio.release.sys.global.dec.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k34(unsigned* p, unsigned v) { asm volatile("red.async.mmio.release.sys.global.and.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k35(unsigned* p, unsigned v) { asm volatile("red.async.mmio.release.sys.global.or.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k36(unsigned* p, unsigned v) { asm volatile("red.async.mmio.release.sys.global.xor.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k37(unsigned long long* p, unsigned long long v) { asm volatile("red.async.mmio.release.sys.global.add.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k38(unsigned long long* p, unsigned long long v) { asm volatile("red.async.mmio.release.sys.global.add.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k39(unsigned* p, unsigned v) { asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k40(unsigned* p, unsigned v) { asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k41(unsigned* p, unsigned v) { asm volatile("red.relaxed.gpu.global.min.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k42(unsigned* p, unsigned v) { asm volatile("red.relaxed.gpu.global.min.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k43(unsigned* p, unsigned v) { asm volatile("red.relaxed.gpu.global.max.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k44(unsigned* p, unsigned v) { asm volatile("red.relaxed.gpu.global.max.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k45(unsigned* p, unsigned v) { asm volatile("red.relaxed.gpu.global.inc.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k46(unsigned* p, unsigned v) { asm volatile("red.relaxed.gpu.global.dec.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k47(unsigned* p, unsigned v) { asm volatile("red.relaxed.gpu.global.and.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k48(unsigned* p, unsigned v) { asm volatile("red.relaxed.gpu.global.or.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k49(unsigned* p, unsigned v) { asm volatile("red.relaxed.gpu.global.xor.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k50(unsigned short* p, unsigned short v) { asm volatile("st.async.global.b16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k51(unsigned short* p, unsigned short v) { asm volatile("st.async.global.u16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k52(unsigned short* p, unsigned short v) { asm volatile("st.async.global.s16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k53(unsigned* p, unsigned v) { asm volatile("st.async.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k54(unsigned* p, unsigned v) { asm volatile("st.async.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k55(unsigned* p, unsigned v) { asm volatile("st.async.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k56(float* p, float v) { asm volatile("st.async.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
__global__ void k57(unsigned long long* p, unsigned long long v) { asm volatile("st.async.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k58(unsigned long long* p, unsigned long long v) { asm volatile("st.async.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k59(unsigned long long* p, unsigned long long v) { asm volatile("st.async.global.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k60(double* p, double v) { asm volatile("st.async.global.f64 [%0], %1;" :: "l"(p), "d"(v) : "memory"); }
__global__ void k61(unsigned short* p, unsigned short v) { asm volatile("st.async.weak.global.b16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k62(unsigned short* p, unsigned short v) { asm volatile("st.async.weak.global.u16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k63(unsigned short* p, unsigned short v) { asm volatile("st.async.weak.global.s16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k64(unsigned* p, unsigned v) { asm volatile("st.async.weak.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k65(unsigned* p, unsigned v) { asm volatile("st.async.weak.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k66(unsigned* p, unsigned v) { asm volatile("st.async.weak.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k67(float* p, float v) { asm volatile("st.async.weak.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
__global__ void k68(unsigned long long* p, unsigned long long v) { asm volatile("st.async.weak.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k69(unsigned long long* p, unsigned long long v) { asm volatile("st.async.weak.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k70(unsigned long long* p, unsigned long long v) { asm volatile("st.async.weak.global.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k71(double* p, double v) { asm volatile("st.async.weak.global.f64 [%0], %1;" :: "l"(p), "d"(v) : "memory"); }
__global__ void k72(unsigned short* p, unsigned short v) { asm volatile("st.async.gpu.global.b16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k73(unsigned short* p, unsigned short v) { asm volatile("st.async.gpu.global.u16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k74(unsigned short* p, unsigned short v) { asm volatile("st.async.gpu.global.s16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k75(unsigned* p, unsigned v) { asm volatile("st.async.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k76(unsigned* p, unsigned v) { asm volatile("st.async.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k77(unsigned* p, unsigned v) { asm volatile("st.async.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k78(float* p, float v) { asm volatile("st.async.gpu.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
__global__ void k79(unsigned long long* p, unsigned long long v) { asm volatile("st.async.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k80(unsigned long long* p, unsigned long long v) { asm volatile("st.async.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k81(unsigned long long* p, unsigned long long v) { asm volatile("st.async.gpu.global.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k82(double* p, double v) { asm volatile("st.async.gpu.global.f64 [%0], %1;" :: "l"(p), "d"(v) : "memory"); }
__global__ void k83(unsigned short* p, unsigned short v) { asm volatile("st.async.sys.global.b16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k84(unsigned short* p, unsigned short v) { asm volatile("st.async.sys.global.u16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k85(unsigned short* p, unsigned short v) { asm volatile("st.async.sys.global.s16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k86(unsigned* p, unsigned v) { asm volatile("st.async.sys.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k87(unsigned* p, unsigned v) { asm volatile("st.async.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k88(unsigned* p, unsigned v) { asm volatile("st.async.sys.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k89(float* p, float v) { asm volatile("st.async.sys.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
__global__ void k90(unsigned long long* p, unsigned long long v) { asm volatile("st.async.sys.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k91(unsigned long long* p, unsigned long long v) { asm volatile("st.async.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k92(unsigned long long* p, unsigned long long v) { asm volatile("st.async.sys.global.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k93(double* p, double v) { asm volatile("st.async.sys.global.f64 [%0], %1;" :: "l"(p), "d"(v) : "memory"); }
__global__ void k94(unsigned short* p, unsigned short v) { asm volatile("st.async.release.gpu.global.b16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k95(unsigned short* p, unsigned short v) { asm volatile("st.async.release.gpu.global.u16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k96(unsigned short* p, unsigned short v) { asm volatile("st.async.release.gpu.global.s16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k97(unsigned* p, unsigned v) { asm volatile("st.async.release.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k98(unsigned* p, unsigned v) { asm volatile("st.async.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k99(unsigned* p, unsigned v) { asm volatile("st.async.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k100(float* p, float v) { asm volatile("st.async.release.gpu.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
__global__ void k101(unsigned long long* p, unsigned long long v) { asm volatile("st.async.release.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k102(unsigned long long* p, unsigned long long v) { asm volatile("st.async.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k103(unsigned long long* p, unsigned long long v) { asm volatile("st.async.release.gpu.global.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k104(double* p, double v) { asm volatile("st.async.release.gpu.global.f64 [%0], %1;" :: "l"(p), "d"(v) : "memory"); }
__global__ void k105(unsigned short* p, unsigned short v) { asm volatile("st.async.release.sys.global.b16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k106(unsigned short* p, unsigned short v) { asm volatile("st.async.release.sys.global.u16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k107(unsigned short* p, unsigned short v) { asm volatile("st.async.release.sys.global.s16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k108(unsigned* p, unsigned v) { asm volatile("st.async.release.sys.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k109(unsigned* p, unsigned v) { asm volatile("st.async.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k110(unsigned* p, unsigned v) { asm volatile("st.async.release.sys.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k111(float* p, float v) { asm volatile("st.async.release.sys.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
__global__ void k112(unsigned long long* p, unsigned long long v) { asm volatile("st.async.release.sys.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k113(unsigned long long* p, unsigned long long v) { asm volatile("st.async.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k114(unsigned long long* p, unsigned long long v) { asm volatile("st.async.release.sys.global.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k115(double* p, double v) { asm volatile("st.async.release.sys.global.f64 [%0], %1;" :: "l"(p), "d"(v) : "memory"); }
__global__ void k116(unsigned short* p, unsigned short v) { asm volatile("st.async.mmio.release.sys.global.b16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k117(unsigned short* p, unsigned short v) { asm volatile("st.async.mmio.release.sys.global.u16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k118(unsigned short* p, unsigned short v) { asm volatile("st.async.mmio.release.sys.global.s16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
__global__ void k119(unsigned* p, unsigned v) { asm volatile("st.async.mmio.release.sys.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k120(unsigned* p, unsigned v) { asm volatile("st.async.mmio.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k121(unsigned* p, unsigned v) { asm volatile("st.async.mmio.release.sys.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void k122(float* p, float v) { asm volatile("st.async.mmio.release.sys.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
__global__ void k123(unsigned long long* p, unsigned long long v) { asm volatile("st.async.mmio.release.sys.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k124(unsigned long long* p, unsigned long long v) { asm volatile("st.async.mmio.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k125(unsigned long long* p, unsigned long long v) { asm volatile("st.async.mmio.release.sys.global.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__global__ void k126(double* p, double v) { asm volatile("st.async.mmio.release.sys.global.f64 [%0], %1;" :: "l"(p), "d"(v) : "memory"); }
__global__ void k127(unsigned* p, unsigned v) { asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
typedef void (*Launch)(void*, const unsigned char*);
static const char* names[] = {"red.async.relaxed.gpu.global.add.u32 [%0], %1;","red.async.relaxed.gpu.global.add.s32 [%0], %1;","red.async.relaxed.gpu.global.min.u32 [%0], %1;","red.async.relaxed.gpu.global.min.s32 [%0], %1;","red.async.relaxed.gpu.global.max.u32 [%0], %1;","red.async.relaxed.gpu.global.max.s32 [%0], %1;","red.async.relaxed.gpu.global.inc.u32 [%0], %1;","red.async.relaxed.gpu.global.dec.u32 [%0], %1;","red.async.relaxed.gpu.global.and.b32 [%0], %1;","red.async.relaxed.gpu.global.or.b32 [%0], %1;","red.async.relaxed.gpu.global.xor.b32 [%0], %1;","red.async.relaxed.gpu.global.add.u64 [%0], %1;","red.async.relaxed.gpu.global.add.s64 [%0], %1;","red.async.release.sys.global.add.u32 [%0], %1;","red.async.release.sys.global.add.s32 [%0], %1;","red.async.release.sys.global.min.u32 [%0], %1;","red.async.release.sys.global.min.s32 [%0], %1;","red.async.release.sys.global.max.u32 [%0], %1;","red.async.release.sys.global.max.s32 [%0], %1;","red.async.release.sys.global.inc.u32 [%0], %1;","red.async.release.sys.global.dec.u32 [%0], %1;","red.async.release.sys.global.and.b32 [%0], %1;","red.async.release.sys.global.or.b32 [%0], %1;","red.async.release.sys.global.xor.b32 [%0], %1;","red.async.release.sys.global.add.u64 [%0], %1;","red.async.release.sys.global.add.s64 [%0], %1;","red.async.mmio.release.sys.global.add.u32 [%0], %1;","red.async.mmio.release.sys.global.add.s32 [%0], %1;","red.async.mmio.release.sys.global.min.u32 [%0], %1;","red.async.mmio.release.sys.global.min.s32 [%0], %1;","red.async.mmio.release.sys.global.max.u32 [%0], %1;","red.async.mmio.release.sys.global.max.s32 [%0], %1;","red.async.mmio.release.sys.global.inc.u32 [%0], %1;","red.async.mmio.release.sys.global.dec.u32 [%0], %1;","red.async.mmio.release.sys.global.and.b32 [%0], %1;","red.async.mmio.release.sys.global.or.b32 [%0], %1;","red.async.mmio.release.sys.global.xor.b32 [%0], %1;","red.async.mmio.release.sys.global.add.u64 [%0], %1;","red.async.mmio.release.sys.global.add.s64 [%0], %1;","red.relaxed.gpu.global.add.u32 [%0], %1;","red.relaxed.gpu.global.add.s32 [%0], %1;","red.relaxed.gpu.global.min.u32 [%0], %1;","red.relaxed.gpu.global.min.s32 [%0], %1;","red.relaxed.gpu.global.max.u32 [%0], %1;","red.relaxed.gpu.global.max.s32 [%0], %1;","red.relaxed.gpu.global.inc.u32 [%0], %1;","red.relaxed.gpu.global.dec.u32 [%0], %1;","red.relaxed.gpu.global.and.b32 [%0], %1;","red.relaxed.gpu.global.or.b32 [%0], %1;","red.relaxed.gpu.global.xor.b32 [%0], %1;","st.async.global.b16 [%0], %1;","st.async.global.u16 [%0], %1;","st.async.global.s16 [%0], %1;","st.async.global.b32 [%0], %1;","st.async.global.u32 [%0], %1;","st.async.global.s32 [%0], %1;","st.async.global.f32 [%0], %1;","st.async.global.b64 [%0], %1;","st.async.global.u64 [%0], %1;","st.async.global.s64 [%0], %1;","st.async.global.f64 [%0], %1;","st.async.weak.global.b16 [%0], %1;","st.async.weak.global.u16 [%0], %1;","st.async.weak.global.s16 [%0], %1;","st.async.weak.global.b32 [%0], %1;","st.async.weak.global.u32 [%0], %1;","st.async.weak.global.s32 [%0], %1;","st.async.weak.global.f32 [%0], %1;","st.async.weak.global.b64 [%0], %1;","st.async.weak.global.u64 [%0], %1;","st.async.weak.global.s64 [%0], %1;","st.async.weak.global.f64 [%0], %1;","st.async.gpu.global.b16 [%0], %1;","st.async.gpu.global.u16 [%0], %1;","st.async.gpu.global.s16 [%0], %1;","st.async.gpu.global.b32 [%0], %1;","st.async.gpu.global.u32 [%0], %1;","st.async.gpu.global.s32 [%0], %1;","st.async.gpu.global.f32 [%0], %1;","st.async.gpu.global.b64 [%0], %1;","st.async.gpu.global.u64 [%0], %1;","st.async.gpu.global.s64 [%0], %1;","st.async.gpu.global.f64 [%0], %1;","st.async.sys.global.b16 [%0], %1;","st.async.sys.global.u16 [%0], %1;","st.async.sys.global.s16 [%0], %1;","st.async.sys.global.b32 [%0], %1;","st.async.sys.global.u32 [%0], %1;","st.async.sys.global.s32 [%0], %1;","st.async.sys.global.f32 [%0], %1;","st.async.sys.global.b64 [%0], %1;","st.async.sys.global.u64 [%0], %1;","st.async.sys.global.s64 [%0], %1;","st.async.sys.global.f64 [%0], %1;","st.async.release.gpu.global.b16 [%0], %1;","st.async.release.gpu.global.u16 [%0], %1;","st.async.release.gpu.global.s16 [%0], %1;","st.async.release.gpu.global.b32 [%0], %1;","st.async.release.gpu.global.u32 [%0], %1;","st.async.release.gpu.global.s32 [%0], %1;","st.async.release.gpu.global.f32 [%0], %1;","st.async.release.gpu.global.b64 [%0], %1;","st.async.release.gpu.global.u64 [%0], %1;","st.async.release.gpu.global.s64 [%0], %1;","st.async.release.gpu.global.f64 [%0], %1;","st.async.release.sys.global.b16 [%0], %1;","st.async.release.sys.global.u16 [%0], %1;","st.async.release.sys.global.s16 [%0], %1;","st.async.release.sys.global.b32 [%0], %1;","st.async.release.sys.global.u32 [%0], %1;","st.async.release.sys.global.s32 [%0], %1;","st.async.release.sys.global.f32 [%0], %1;","st.async.release.sys.global.b64 [%0], %1;","st.async.release.sys.global.u64 [%0], %1;","st.async.release.sys.global.s64 [%0], %1;","st.async.release.sys.global.f64 [%0], %1;","st.async.mmio.release.sys.global.b16 [%0], %1;","st.async.mmio.release.sys.global.u16 [%0], %1;","st.async.mmio.release.sys.global.s16 [%0], %1;","st.async.mmio.release.sys.global.b32 [%0], %1;","st.async.mmio.release.sys.global.u32 [%0], %1;","st.async.mmio.release.sys.global.s32 [%0], %1;","st.async.mmio.release.sys.global.f32 [%0], %1;","st.async.mmio.release.sys.global.b64 [%0], %1;","st.async.mmio.release.sys.global.u64 [%0], %1;","st.async.mmio.release.sys.global.s64 [%0], %1;","st.async.mmio.release.sys.global.f64 [%0], %1;","st.relaxed.gpu.global.b32 [%0], %1;"};
static const int widths[] = {4,4,4,4,4,4,4,4,4,4,4,8,8,4,4,4,4,4,4,4,4,4,4,4,8,8,4,4,4,4,4,4,4,4,4,4,4,8,8,4,4,4,4,4,4,4,4,4,4,4,2,2,2,4,4,4,4,8,8,8,8,2,2,2,4,4,4,4,8,8,8,8,2,2,2,4,4,4,4,8,8,8,8,2,2,2,4,4,4,4,8,8,8,8,2,2,2,4,4,4,4,8,8,8,8,2,2,2,4,4,4,4,8,8,8,8,2,2,2,4,4,4,4,8,8,8,8,4};
static void launch(int i, void* p, const unsigned char* val) { switch (i) {
  case 0: { unsigned v; memcpy(&v, val, sizeof v); k0<<<1,1>>>((unsigned*)p, v); break; }
  case 1: { unsigned v; memcpy(&v, val, sizeof v); k1<<<1,1>>>((unsigned*)p, v); break; }
  case 2: { unsigned v; memcpy(&v, val, sizeof v); k2<<<1,1>>>((unsigned*)p, v); break; }
  case 3: { unsigned v; memcpy(&v, val, sizeof v); k3<<<1,1>>>((unsigned*)p, v); break; }
  case 4: { unsigned v; memcpy(&v, val, sizeof v); k4<<<1,1>>>((unsigned*)p, v); break; }
  case 5: { unsigned v; memcpy(&v, val, sizeof v); k5<<<1,1>>>((unsigned*)p, v); break; }
  case 6: { unsigned v; memcpy(&v, val, sizeof v); k6<<<1,1>>>((unsigned*)p, v); break; }
  case 7: { unsigned v; memcpy(&v, val, sizeof v); k7<<<1,1>>>((unsigned*)p, v); break; }
  case 8: { unsigned v; memcpy(&v, val, sizeof v); k8<<<1,1>>>((unsigned*)p, v); break; }
  case 9: { unsigned v; memcpy(&v, val, sizeof v); k9<<<1,1>>>((unsigned*)p, v); break; }
  case 10: { unsigned v; memcpy(&v, val, sizeof v); k10<<<1,1>>>((unsigned*)p, v); break; }
  case 11: { unsigned long long v; memcpy(&v, val, sizeof v); k11<<<1,1>>>((unsigned long long*)p, v); break; }
  case 12: { unsigned long long v; memcpy(&v, val, sizeof v); k12<<<1,1>>>((unsigned long long*)p, v); break; }
  case 13: { unsigned v; memcpy(&v, val, sizeof v); k13<<<1,1>>>((unsigned*)p, v); break; }
  case 14: { unsigned v; memcpy(&v, val, sizeof v); k14<<<1,1>>>((unsigned*)p, v); break; }
  case 15: { unsigned v; memcpy(&v, val, sizeof v); k15<<<1,1>>>((unsigned*)p, v); break; }
  case 16: { unsigned v; memcpy(&v, val, sizeof v); k16<<<1,1>>>((unsigned*)p, v); break; }
  case 17: { unsigned v; memcpy(&v, val, sizeof v); k17<<<1,1>>>((unsigned*)p, v); break; }
  case 18: { unsigned v; memcpy(&v, val, sizeof v); k18<<<1,1>>>((unsigned*)p, v); break; }
  case 19: { unsigned v; memcpy(&v, val, sizeof v); k19<<<1,1>>>((unsigned*)p, v); break; }
  case 20: { unsigned v; memcpy(&v, val, sizeof v); k20<<<1,1>>>((unsigned*)p, v); break; }
  case 21: { unsigned v; memcpy(&v, val, sizeof v); k21<<<1,1>>>((unsigned*)p, v); break; }
  case 22: { unsigned v; memcpy(&v, val, sizeof v); k22<<<1,1>>>((unsigned*)p, v); break; }
  case 23: { unsigned v; memcpy(&v, val, sizeof v); k23<<<1,1>>>((unsigned*)p, v); break; }
  case 24: { unsigned long long v; memcpy(&v, val, sizeof v); k24<<<1,1>>>((unsigned long long*)p, v); break; }
  case 25: { unsigned long long v; memcpy(&v, val, sizeof v); k25<<<1,1>>>((unsigned long long*)p, v); break; }
  case 26: { unsigned v; memcpy(&v, val, sizeof v); k26<<<1,1>>>((unsigned*)p, v); break; }
  case 27: { unsigned v; memcpy(&v, val, sizeof v); k27<<<1,1>>>((unsigned*)p, v); break; }
  case 28: { unsigned v; memcpy(&v, val, sizeof v); k28<<<1,1>>>((unsigned*)p, v); break; }
  case 29: { unsigned v; memcpy(&v, val, sizeof v); k29<<<1,1>>>((unsigned*)p, v); break; }
  case 30: { unsigned v; memcpy(&v, val, sizeof v); k30<<<1,1>>>((unsigned*)p, v); break; }
  case 31: { unsigned v; memcpy(&v, val, sizeof v); k31<<<1,1>>>((unsigned*)p, v); break; }
  case 32: { unsigned v; memcpy(&v, val, sizeof v); k32<<<1,1>>>((unsigned*)p, v); break; }
  case 33: { unsigned v; memcpy(&v, val, sizeof v); k33<<<1,1>>>((unsigned*)p, v); break; }
  case 34: { unsigned v; memcpy(&v, val, sizeof v); k34<<<1,1>>>((unsigned*)p, v); break; }
  case 35: { unsigned v; memcpy(&v, val, sizeof v); k35<<<1,1>>>((unsigned*)p, v); break; }
  case 36: { unsigned v; memcpy(&v, val, sizeof v); k36<<<1,1>>>((unsigned*)p, v); break; }
  case 37: { unsigned long long v; memcpy(&v, val, sizeof v); k37<<<1,1>>>((unsigned long long*)p, v); break; }
  case 38: { unsigned long long v; memcpy(&v, val, sizeof v); k38<<<1,1>>>((unsigned long long*)p, v); break; }
  case 39: { unsigned v; memcpy(&v, val, sizeof v); k39<<<1,1>>>((unsigned*)p, v); break; }
  case 40: { unsigned v; memcpy(&v, val, sizeof v); k40<<<1,1>>>((unsigned*)p, v); break; }
  case 41: { unsigned v; memcpy(&v, val, sizeof v); k41<<<1,1>>>((unsigned*)p, v); break; }
  case 42: { unsigned v; memcpy(&v, val, sizeof v); k42<<<1,1>>>((unsigned*)p, v); break; }
  case 43: { unsigned v; memcpy(&v, val, sizeof v); k43<<<1,1>>>((unsigned*)p, v); break; }
  case 44: { unsigned v; memcpy(&v, val, sizeof v); k44<<<1,1>>>((unsigned*)p, v); break; }
  case 45: { unsigned v; memcpy(&v, val, sizeof v); k45<<<1,1>>>((unsigned*)p, v); break; }
  case 46: { unsigned v; memcpy(&v, val, sizeof v); k46<<<1,1>>>((unsigned*)p, v); break; }
  case 47: { unsigned v; memcpy(&v, val, sizeof v); k47<<<1,1>>>((unsigned*)p, v); break; }
  case 48: { unsigned v; memcpy(&v, val, sizeof v); k48<<<1,1>>>((unsigned*)p, v); break; }
  case 49: { unsigned v; memcpy(&v, val, sizeof v); k49<<<1,1>>>((unsigned*)p, v); break; }
  case 50: { unsigned short v; memcpy(&v, val, sizeof v); k50<<<1,1>>>((unsigned short*)p, v); break; }
  case 51: { unsigned short v; memcpy(&v, val, sizeof v); k51<<<1,1>>>((unsigned short*)p, v); break; }
  case 52: { unsigned short v; memcpy(&v, val, sizeof v); k52<<<1,1>>>((unsigned short*)p, v); break; }
  case 53: { unsigned v; memcpy(&v, val, sizeof v); k53<<<1,1>>>((unsigned*)p, v); break; }
  case 54: { unsigned v; memcpy(&v, val, sizeof v); k54<<<1,1>>>((unsigned*)p, v); break; }
  case 55: { unsigned v; memcpy(&v, val, sizeof v); k55<<<1,1>>>((unsigned*)p, v); break; }
  case 56: { float v; memcpy(&v, val, sizeof v); k56<<<1,1>>>((float*)p, v); break; }
  case 57: { unsigned long long v; memcpy(&v, val, sizeof v); k57<<<1,1>>>((unsigned long long*)p, v); break; }
  case 58: { unsigned long long v; memcpy(&v, val, sizeof v); k58<<<1,1>>>((unsigned long long*)p, v); break; }
  case 59: { unsigned long long v; memcpy(&v, val, sizeof v); k59<<<1,1>>>((unsigned long long*)p, v); break; }
  case 60: { double v; memcpy(&v, val, sizeof v); k60<<<1,1>>>((double*)p, v); break; }
  case 61: { unsigned short v; memcpy(&v, val, sizeof v); k61<<<1,1>>>((unsigned short*)p, v); break; }
  case 62: { unsigned short v; memcpy(&v, val, sizeof v); k62<<<1,1>>>((unsigned short*)p, v); break; }
  case 63: { unsigned short v; memcpy(&v, val, sizeof v); k63<<<1,1>>>((unsigned short*)p, v); break; }
  case 64: { unsigned v; memcpy(&v, val, sizeof v); k64<<<1,1>>>((unsigned*)p, v); break; }
  case 65: { unsigned v; memcpy(&v, val, sizeof v); k65<<<1,1>>>((unsigned*)p, v); break; }
  case 66: { unsigned v; memcpy(&v, val, sizeof v); k66<<<1,1>>>((unsigned*)p, v); break; }
  case 67: { float v; memcpy(&v, val, sizeof v); k67<<<1,1>>>((float*)p, v); break; }
  case 68: { unsigned long long v; memcpy(&v, val, sizeof v); k68<<<1,1>>>((unsigned long long*)p, v); break; }
  case 69: { unsigned long long v; memcpy(&v, val, sizeof v); k69<<<1,1>>>((unsigned long long*)p, v); break; }
  case 70: { unsigned long long v; memcpy(&v, val, sizeof v); k70<<<1,1>>>((unsigned long long*)p, v); break; }
  case 71: { double v; memcpy(&v, val, sizeof v); k71<<<1,1>>>((double*)p, v); break; }
  case 72: { unsigned short v; memcpy(&v, val, sizeof v); k72<<<1,1>>>((unsigned short*)p, v); break; }
  case 73: { unsigned short v; memcpy(&v, val, sizeof v); k73<<<1,1>>>((unsigned short*)p, v); break; }
  case 74: { unsigned short v; memcpy(&v, val, sizeof v); k74<<<1,1>>>((unsigned short*)p, v); break; }
  case 75: { unsigned v; memcpy(&v, val, sizeof v); k75<<<1,1>>>((unsigned*)p, v); break; }
  case 76: { unsigned v; memcpy(&v, val, sizeof v); k76<<<1,1>>>((unsigned*)p, v); break; }
  case 77: { unsigned v; memcpy(&v, val, sizeof v); k77<<<1,1>>>((unsigned*)p, v); break; }
  case 78: { float v; memcpy(&v, val, sizeof v); k78<<<1,1>>>((float*)p, v); break; }
  case 79: { unsigned long long v; memcpy(&v, val, sizeof v); k79<<<1,1>>>((unsigned long long*)p, v); break; }
  case 80: { unsigned long long v; memcpy(&v, val, sizeof v); k80<<<1,1>>>((unsigned long long*)p, v); break; }
  case 81: { unsigned long long v; memcpy(&v, val, sizeof v); k81<<<1,1>>>((unsigned long long*)p, v); break; }
  case 82: { double v; memcpy(&v, val, sizeof v); k82<<<1,1>>>((double*)p, v); break; }
  case 83: { unsigned short v; memcpy(&v, val, sizeof v); k83<<<1,1>>>((unsigned short*)p, v); break; }
  case 84: { unsigned short v; memcpy(&v, val, sizeof v); k84<<<1,1>>>((unsigned short*)p, v); break; }
  case 85: { unsigned short v; memcpy(&v, val, sizeof v); k85<<<1,1>>>((unsigned short*)p, v); break; }
  case 86: { unsigned v; memcpy(&v, val, sizeof v); k86<<<1,1>>>((unsigned*)p, v); break; }
  case 87: { unsigned v; memcpy(&v, val, sizeof v); k87<<<1,1>>>((unsigned*)p, v); break; }
  case 88: { unsigned v; memcpy(&v, val, sizeof v); k88<<<1,1>>>((unsigned*)p, v); break; }
  case 89: { float v; memcpy(&v, val, sizeof v); k89<<<1,1>>>((float*)p, v); break; }
  case 90: { unsigned long long v; memcpy(&v, val, sizeof v); k90<<<1,1>>>((unsigned long long*)p, v); break; }
  case 91: { unsigned long long v; memcpy(&v, val, sizeof v); k91<<<1,1>>>((unsigned long long*)p, v); break; }
  case 92: { unsigned long long v; memcpy(&v, val, sizeof v); k92<<<1,1>>>((unsigned long long*)p, v); break; }
  case 93: { double v; memcpy(&v, val, sizeof v); k93<<<1,1>>>((double*)p, v); break; }
  case 94: { unsigned short v; memcpy(&v, val, sizeof v); k94<<<1,1>>>((unsigned short*)p, v); break; }
  case 95: { unsigned short v; memcpy(&v, val, sizeof v); k95<<<1,1>>>((unsigned short*)p, v); break; }
  case 96: { unsigned short v; memcpy(&v, val, sizeof v); k96<<<1,1>>>((unsigned short*)p, v); break; }
  case 97: { unsigned v; memcpy(&v, val, sizeof v); k97<<<1,1>>>((unsigned*)p, v); break; }
  case 98: { unsigned v; memcpy(&v, val, sizeof v); k98<<<1,1>>>((unsigned*)p, v); break; }
  case 99: { unsigned v; memcpy(&v, val, sizeof v); k99<<<1,1>>>((unsigned*)p, v); break; }
  case 100: { float v; memcpy(&v, val, sizeof v); k100<<<1,1>>>((float*)p, v); break; }
  case 101: { unsigned long long v; memcpy(&v, val, sizeof v); k101<<<1,1>>>((unsigned long long*)p, v); break; }
  case 102: { unsigned long long v; memcpy(&v, val, sizeof v); k102<<<1,1>>>((unsigned long long*)p, v); break; }
  case 103: { unsigned long long v; memcpy(&v, val, sizeof v); k103<<<1,1>>>((unsigned long long*)p, v); break; }
  case 104: { double v; memcpy(&v, val, sizeof v); k104<<<1,1>>>((double*)p, v); break; }
  case 105: { unsigned short v; memcpy(&v, val, sizeof v); k105<<<1,1>>>((unsigned short*)p, v); break; }
  case 106: { unsigned short v; memcpy(&v, val, sizeof v); k106<<<1,1>>>((unsigned short*)p, v); break; }
  case 107: { unsigned short v; memcpy(&v, val, sizeof v); k107<<<1,1>>>((unsigned short*)p, v); break; }
  case 108: { unsigned v; memcpy(&v, val, sizeof v); k108<<<1,1>>>((unsigned*)p, v); break; }
  case 109: { unsigned v; memcpy(&v, val, sizeof v); k109<<<1,1>>>((unsigned*)p, v); break; }
  case 110: { unsigned v; memcpy(&v, val, sizeof v); k110<<<1,1>>>((unsigned*)p, v); break; }
  case 111: { float v; memcpy(&v, val, sizeof v); k111<<<1,1>>>((float*)p, v); break; }
  case 112: { unsigned long long v; memcpy(&v, val, sizeof v); k112<<<1,1>>>((unsigned long long*)p, v); break; }
  case 113: { unsigned long long v; memcpy(&v, val, sizeof v); k113<<<1,1>>>((unsigned long long*)p, v); break; }
  case 114: { unsigned long long v; memcpy(&v, val, sizeof v); k114<<<1,1>>>((unsigned long long*)p, v); break; }
  case 115: { double v; memcpy(&v, val, sizeof v); k115<<<1,1>>>((double*)p, v); break; }
  case 116: { unsigned short v; memcpy(&v, val, sizeof v); k116<<<1,1>>>((unsigned short*)p, v); break; }
  case 117: { unsigned short v; memcpy(&v, val, sizeof v); k117<<<1,1>>>((unsigned short*)p, v); break; }
  case 118: { unsigned short v; memcpy(&v, val, sizeof v); k118<<<1,1>>>((unsigned short*)p, v); break; }
  case 119: { unsigned v; memcpy(&v, val, sizeof v); k119<<<1,1>>>((unsigned*)p, v); break; }
  case 120: { unsigned v; memcpy(&v, val, sizeof v); k120<<<1,1>>>((unsigned*)p, v); break; }
  case 121: { unsigned v; memcpy(&v, val, sizeof v); k121<<<1,1>>>((unsigned*)p, v); break; }
  case 122: { float v; memcpy(&v, val, sizeof v); k122<<<1,1>>>((float*)p, v); break; }
  case 123: { unsigned long long v; memcpy(&v, val, sizeof v); k123<<<1,1>>>((unsigned long long*)p, v); break; }
  case 124: { unsigned long long v; memcpy(&v, val, sizeof v); k124<<<1,1>>>((unsigned long long*)p, v); break; }
  case 125: { unsigned long long v; memcpy(&v, val, sizeof v); k125<<<1,1>>>((unsigned long long*)p, v); break; }
  case 126: { double v; memcpy(&v, val, sizeof v); k126<<<1,1>>>((double*)p, v); break; }
  case 127: { unsigned v; memcpy(&v, val, sizeof v); k127<<<1,1>>>((unsigned*)p, v); break; }
  } }

int main(int argc, char** argv) {
  const int n = sizeof(names) / sizeof(*names);
  if (argc < 2) { printf("%d\n", n); return 0; }
  const int i = atoi(argv[1]);
  // memory: 64 bytes canary 0xa5, target at offset 32; value bytes fixed
  const unsigned char init[8] = {0xf5, 0xf0, 0x12, 0x80, 0x78, 0x56, 0x34, 0x92};
  const unsigned char val[8] = {0x3c, 0x0f, 0x00, 0x00, 0x01, 0x00, 0x00, 0x80};
  unsigned char host[64]; memset(host, 0xa5, 64); memcpy(host + 32, init, 8);
  unsigned char* d; cudaMalloc(&d, 64); cudaMemcpy(d, host, 64, cudaMemcpyHostToDevice);
  launch(i, d + 32, val);
  cudaError_t e = cudaDeviceSynchronize();
  printf("%-52s w=%d ptrhi=%s err=%d", names[i], widths[i], ((unsigned long long)d >> 32) ? "yes" : "no", (int)e);
  if (!e) { cudaMemcpy(host, d, 64, cudaMemcpyDeviceToHost); printf(" |"); for (int j = 0; j < 64; j++) if (j < 32 || j >= 40 ? host[j] != 0xa5 : 1) printf(" %d:%02x", j, host[j]); }
  printf("\n");
  return 0;
}
