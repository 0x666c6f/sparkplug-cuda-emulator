"""make.py FOLDER: write reduce.cu there, the 117 sured.b statements that ptxas 13.5 takes for an sm_121a, for nvcc and for tools/inline_ptx.py.
Kernel F runs one statement in each of 256 lanes, at the place and with the value that run.cpp gives the lane."""
import sys
from pathlib import Path

TYPES = {'add': ['u32', 's32', 'u64'], 'min': ['u32', 's32', 'u64', 's64'], 'max': ['u32', 's32', 'u64', 's64'], 'and': ['b32'], 'or': ['b32']}
GEOMETRIES = {'1d': 1, '2d': 2, '3d': 3}
MODES = ['trap', 'clamp', 'zero']
FORMS = [(op, g, t, m) for op, types in TYPES.items() for g in GEOMETRIES for t in types for m in MODES]


def name(form):
    return 'sured.b.{}.{}.{}.{}'.format(*form)


def source():
    out = ['''// SPDX-License-Identifier: Apache-2.0
// Written by tests/ptx_surface_reduce/make.py.
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "ptx_traps.h"
#endif''']
    for i, form in enumerate(FORMS):
        op, g, t, m = form
        n = GEOMETRIES[g]
        coords = ', '.join(f'%{k + 1}' for k in range(4 if n == 3 else n))
        wide = t.endswith('64')
        ins = ['"l"(s)'] + [f'"r"(q[{k}])' for k in range(n)] + (['"r"(int(threadIdx.x) * 7 - 50)'] if n == 3 else [])  # PTX has a fourth number in 3d that says nothing
        ins.append('"l"(v[threadIdx.x])' if wide else '"r"(unsigned(v[threadIdx.x]))')
        out.append(f'__global__ void reduce{i}(cudaSurfaceObject_t s, const int* p, const unsigned long long* v) {{\n'
                   f'  const int* q = p + 3 * threadIdx.x;\n'
                   f'  asm volatile("{name(form)} [%0, {{{coords}}}], %{len(ins) - 1};" : : {", ".join(ins)} : "memory");\n}}')
    out.append('using Kernel = void (*)(cudaSurfaceObject_t, const int*, const unsigned long long*);')
    out.append('static Kernel const kernels[] = {' + ', '.join(f'reduce{i}' for i in range(len(FORMS))) + '};')
    out.append('struct Form { const char* name; int axes, bytes, mode; };  // mode 0 trap, 1 clamp, 2 zero')
    out.append('static const Form forms[] = {\n' + ',\n'.join(
        f'    {{"{name(f)}", {GEOMETRIES[f[1]]}, {8 if f[2].endswith("64") else 4}, {MODES.index(f[3])}}}' for f in FORMS) + '};')
    return '\n'.join(out) + '\n'


if __name__ == '__main__':
    (Path(sys.argv[1]) / 'reduce.cu').write_text(source())
