# SPDX-License-Identifier: Apache-2.0
"""The 800 ptxas sm_121a-accepted spellings of the FP16, BF16 and f32-vector atom/red .add (FLOAT_ADDS and FLOAT_ADD_ORDERS of
tools/inline_ptx.py: .noftz f16, bf16, f16x2 and bf16x2, and .v2 and .v4 f32; every .sem and scope, in generic, global, shared and
shared::cta memory), the values each case adds, and one case of C++ for each (cases.inc, kinds.inc)."""
import sys
from pathlib import Path

M64 = (1 << 64) - 1
# (suffix, components, bytes of one, format, constraint, C type of one register, registers)
DATAS = (('.noftz.f16', 1, 2, 'f16', 'h', 'uint16_t', 1), ('.noftz.bf16', 1, 2, 'bf16', 'h', 'uint16_t', 1),
         ('.noftz.f16x2', 2, 2, 'f16', 'r', 'uint32_t', 1), ('.noftz.bf16x2', 2, 2, 'bf16', 'r', 'uint32_t', 1),
         ('.v2.f32', 2, 4, 'f32', 'f', 'float', 2), ('.v4.f32', 4, 4, 'f32', 'f', 'float', 4))
EDGES = {
    'f16': (0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x7D01, 0x3C01, 0x1400),
    'bf16': (0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0x7F81, 0x3F81, 0x3B80),
    'f32': (0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x00800000, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF,
            0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001, 0x3F800001, 0x33800000)}
# What each of the 16 lanes that meet at one address adds, by component: sums that are exact in any order.
CONTENDED = {'f16': (0x3E00, 0x3A00), 'bf16': (0x3FC0, 0x3F40), 'f32': (0x3FC00000, 0x3F400000, 0x40400000, 0x3EC00000)}


def forms():
    """(opcode, is atom, space: 0 generic, 1 global, 2 shared, data)"""
    out = []
    for op in ('atom', 'red'):
        for sem in ('', '.relaxed', '.acquire', '.release', '.acq_rel'):
            if op == 'red' and sem in ('.acquire', '.acq_rel'):
                continue
            for scope in ('', '.cta', '.cluster', '.gpu', '.sys'):
                for space, sp in (('', 0), ('.global', 1), ('.shared', 2), ('.shared::cta', 2)):
                    for data in DATAS:
                        if data[6] > 1 and sp == 2:
                            continue
                        out.append((f'{op}{sem}{scope}{space}.add{data[0]}', op == 'atom', sp, data))
    return out


def value(f, t, c, which, fmt):
    """Component c of lane t of form f: which 0 is what memory holds first, 1 what the lane adds. Lanes 0-7 take edges, 8-15 mixed bits."""
    if t < 8:
        e = EDGES[fmt]
        return e[(t * 5 + c * 3 + which * 7 + f) % len(e)]
    h = ((((f * 32 + t) * 8 + c) * 2 + which + 1) * 0x9E3779B97F4A7C15) & M64
    h ^= h >> 29
    return (h >> 48) & 0xFFFF if fmt != 'f32' else (h >> 32) & 0xFFFFFFFF


def generate(path):
    lines = []
    for f, (op, atom, sp, (tail, comps, cb, fmt, k, c, regs)) in enumerate(forms()):
        addr = '"r"(sa)' if sp == 2 else '"l"(ga)'
        w = comps * cb
        if regs == 1:
            dst, src = '%0', f'%{2 if atom else 1}'
            outs, ins = f'"={k}"(a[0])', f'"{k}"(b[0])'
        else:
            dst = '{' + ', '.join(f'%{i}' for i in range(regs)) + '}'
            src = '{' + ', '.join(f'%{i + (regs + 1 if atom else 1)}' for i in range(regs)) + '}'
            outs = ', '.join(f'"={k}"(a[{i}])' for i in range(regs))
            ins = ', '.join(f'"{k}"(b[{i}])' for i in range(regs))
        head = f'case {f}: {{ {c} a[{regs}], b[{regs}]; memcpy(b, v, {w}); '
        if atom:
            lines.append(head + f'asm volatile("{op} {dst}, [%{regs}], {src};" : {outs} : {addr}, {ins} : "memory"); memcpy(o, a, {w}); }} break;')
        else:
            lines.append(head + f'asm volatile("{op} [%0], {src};" :: {addr}, {ins} : "memory"); }} break;')
    path.write_text('\n'.join(lines) + '\n')
    fs = forms()
    fmts = {'f16': 0, 'bf16': 1, 'f32': 2}
    path.with_name('kinds.inc').write_text(
        f'constexpr unsigned kForms = {len(fs)};\n'
        f'__device__ const unsigned char kShared[kForms] = {{{", ".join("1" if sp == 2 else "0" for _, _, sp, _ in fs)}}};\n'
        f'static const unsigned char kComps[kForms] = {{{", ".join(str(d[1]) for *_, d in fs)}}};\n'
        f'static const unsigned char kBytes[kForms] = {{{", ".join(str(d[2]) for *_, d in fs)}}};\n'
        f'static const unsigned char kFormat[kForms] = {{{", ".join(str(fmts[d[3]]) for *_, d in fs)}}};\n')


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
