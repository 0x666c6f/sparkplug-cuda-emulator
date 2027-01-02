# SPDX-License-Identifier: Apache-2.0
"""usage.py MATRIX OUT: for each layout that ptxas takes, which of the offset components and the compare value its SASS uses,
and the modifiers of the texture instruction. Each operand is loaded from a place of its own; a load that ptxas drops is an unused operand."""
import subprocess, sys, os, re, tempfile, concurrent.futures as cf
BIN = '/usr/local/cuda-13.5/bin/'
PLACES = {'%r24': 0x390, '%r25': 0x3a0, '%r26': 0x3b0, '%r27': 0x3c0, '%f30': 0x3d0}
def one(row):
    name, res, osz, depth, layer, level, g, ok, ops = row
    loads = ''.join(f'ld.param.{"f32" if r[1] == "f" else "u32"} {r}, [p{i}];\n' for i, r in enumerate(PLACES))
    src = (f'.version 9.0\n.target sm_121a\n.address_size 64\n.visible .entry k(.param .u64 a, .param .u64 o' + ''.join(f', .param .align 16 .b8 p{i}[16]' for i in range(5)) + ')\n{\n'
           '.reg .u64 %rd<4>;\n.reg .f32 %f<32>;\n.reg .b32 %r<32>;\n.reg .pred %p<4>;\n.reg .f16 %h<8>;\n'
           f'ld.param.u64 %rd1, [a];\nld.param.u64 %rd2, [o];\n{loads}{name} {ops};\n')
    dest = re.match(r'\{([^}]*)\}', ops)[1].split(', ')
    kind = {'h': 'b16', 'f': 'f32', 'r': 'b32'}[dest[0][1]]
    src += ''.join(f'st.global.{kind} [%rd2+{64 + 4 * i}], {d};\n' for i, d in enumerate(dest)) + '}\n'
    with tempfile.TemporaryDirectory() as d:
        open(f'{d}/s.ptx', 'w').write(src)
        subprocess.run([BIN + 'ptxas', '-arch=sm_121a', f'{d}/s.ptx', '-o', f'{d}/s.cubin'], check=True, capture_output=True)
        sass = subprocess.run([BIN + 'cuobjdump', '-sass', f'{d}/s.cubin'], capture_output=True, text=True, check=True).stdout
    used = [r for r, o in PLACES.items() if f'c[0x0][{hex(o)}]' in sass]
    inst = re.search(r'\b(TEX|TLD4|TLD|TXD|TMML)(\.[A-Z0-9.]+)?\s', sass)
    return row, used, (inst[1] + (inst[2] or '')) if inst else '?'
rows = [l.rstrip('\n').split('\t') for l in open(sys.argv[1])]
rows = [r for r in rows if r[7] == '+']
with cf.ThreadPoolExecutor(32) as pool, open(sys.argv[2], 'w') as out:
    for row, used, inst in pool.map(one, rows):
        out.write('\t'.join(row[:7]) + f'\t{inst}\t{",".join(used) or "-"}\t{row[8]}\n')
