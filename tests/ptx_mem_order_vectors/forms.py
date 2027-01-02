# SPDX-License-Identifier: Apache-2.0
"""The 704 memory-ordered ld/st vectors of 32- and 64-bit elements (MEM_ORDER_VEC of tools/inline_ptx.py), and one case of C++ for each (cases.inc)."""
import sys
from pathlib import Path

TYPES = [('b32', 'r', 'uint32_t'), ('u32', 'r', 'uint32_t'), ('s32', 'r', 'uint32_t'), ('f32', 'f', 'float'),
         ('b64', 'l', 'uint64_t'), ('u64', 'l', 'uint64_t'), ('s64', 'l', 'uint64_t'), ('f64', 'd', 'double')]


def forms():
    """(opcode, is a load, space, n, constraint, C type, element bytes)"""
    out = []
    for d, sems in (('ld', ('relaxed', 'acquire')), ('st', ('relaxed', 'release'))):
        for sem in sems:
            for sc in ('cta', 'cluster', 'gpu', 'sys'):
                for sp in ('global', 'shared', 'shared::cta'):
                    for t, k, c in TYPES:
                        w = 4 if t.endswith('32') else 8
                        for n in (2, 4, 8):
                            if n * w > 16 and (sp != 'global' or n * w > 32):
                                continue
                            out.append((f'{d}.{sem}.{sc}.{sp}.v{n}.{t}', d == 'ld', sp, n, k, c, w))
    return out


def generate(path):
    lines = []
    for f, (op, load, sp, n, k, c, w) in enumerate(forms()):
        addr = ('"l"(gsrc)' if load else '"l"(gdst)') if sp == 'global' else ('"r"(ssrc)' if load else '"r"(sdst)')
        regs = ', '.join(f'%{i}' for i in range(n))
        if load:
            outs = ', '.join(f'"={k}"(r[{i}])' for i in range(n))
            lines.append(f'case {f}: {{ {c} r[{n}]; asm volatile("{op} {{{regs}}}, [%{n}];" : {outs} : {addr} : "memory"); memcpy(o, r, {n * w}); }} break;')
        else:
            ins = ', '.join(f'"{k}"(v[{i}])' for i in range(n))
            regs1 = ', '.join(f'%{i + 1}' for i in range(n))
            lines.append(f'case {f}: {{ {c} v[{n}]; memcpy(v, vsrc, {n * w}); asm volatile("{op} [%0], {{{regs1}}};" :: {addr}, {ins} : "memory"); }} break;')
    kinds = ', '.join('0' if load else ('1' if sp == 'global' else '2') for _, load, sp, *_ in forms())
    path.write_text('\n'.join(lines) + '\n')
    path.with_name('kinds.inc').write_text(f'constexpr unsigned kForms = {len(forms())};\n__device__ const unsigned char kKind[kForms] = {{{kinds}}};\n')


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
