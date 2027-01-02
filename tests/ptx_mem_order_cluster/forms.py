# SPDX-License-Identifier: Apache-2.0
"""The 132 memory-ordered ld/st forms of .cluster scope in global, shared and shared::cta memory, and one case of C++ for each (forms.inc)."""
from pathlib import Path
import sys

TYPES = [('b16', 'h', 'uint16_t', 2), ('u16', 'h', 'uint16_t', 2), ('s16', 'h', 'uint16_t', 2), ('b32', 'r', 'uint32_t', 4), ('u32', 'r', 'uint32_t', 4),
         ('s32', 'r', 'uint32_t', 4), ('f32', 'f', 'float', 4), ('b64', 'l', 'uint64_t', 8), ('u64', 'l', 'uint64_t', 8), ('s64', 'l', 'uint64_t', 8), ('f64', 'd', 'double', 8)]
SPACES = ('global', 'shared', 'shared::cta')


def forms():
    """(opcode, is a load, space, type, constraint, C type, bytes)"""
    out = []
    for d, sems in (('ld', ('relaxed', 'acquire')), ('st', ('relaxed', 'release'))):
        for sem in sems:
            for sp in SPACES:
                for t, k, c, w in TYPES:
                    out.append((f'{d}.{sem}.cluster.{sp}.{t}', d == 'ld', sp, t, k, c, w))
    return out


def generate(path):
    lines = []
    for f, (op, load, sp, t, k, c, w) in enumerate(forms()):
        addr = ('"l"(gsrc)' if load else '"l"(gdst)') if sp == 'global' else ('"r"(ssrc)' if load else '"r"(sdst)')
        if load:
            lines.append(f'case {f}: {{ {c} r; asm volatile("{op} %0, [%1];" : "={k}"(r) : {addr} : "memory"); memcpy(o, &r, {w}); }} break;')
        else:
            lines.append(f'case {f}: {{ {c} v; memcpy(&v, vsrc, {w}); asm volatile("{op} [%0], %1;" :: {addr}, "{k}"(v) : "memory"); }} break;')
    kinds = ', '.join('0' if load else ('1' if sp == 'global' else '2') for _, load, sp, *_ in forms())
    path.write_text('\n'.join(lines) + '\n')
    path.with_name('kinds.inc').write_text(f'constexpr unsigned kForms = {len(forms())};\n__device__ const unsigned char kKind[kForms] = {{{kinds}}};\n')


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
