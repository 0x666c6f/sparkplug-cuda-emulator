# SPDX-License-Identifier: Apache-2.0
"""matrix.py OUT.tsv (an offset size b1 is one component in braces): every operand layout of unified-mode tex/tld4 that ptxas 13.5 takes for an sm_121a, not only the first.
A row: name, resident, offset size (0 none), depth, layer type, level type, derivative size, accepted."""
import subprocess, sys, os, tempfile, concurrent.futures as cf
PTXAS = '/usr/local/cuda-13.5/bin/ptxas'
COORDS = {'1d': 1, '2d': 2, '3d': 4, 'a1d': 2, 'a2d': 4, 'cube': 4, 'acube': 4}
LAYERED = ('a1d', 'a2d', 'acube')
def vec(r): return r[0] if len(r) == 1 else '{' + ', '.join(r) + '}'
def ptx(inst, ops):
    decl = '.reg .u64 %rd<4>;\n.reg .f32 %f<32>;\n.reg .b32 %r<32>;\n.reg .pred %p<4>;\n.reg .f16 %h<8>;\n'
    return f'.version 9.0\n.target sm_121a\n.address_size 64\n.visible .entry k(.param .u64 a)\n{{\n{decl}ld.param.u64 %rd1, [a];\n{inst} {ops};\n}}\n'
def rows():
    names = [(f'tex{d}.{g}.{t}.{c}', d or '.base', g, t, c, None) for d in ('', '.level', '.grad') for g in COORDS for t in ('v4.u32', 'v4.s32', 'v4.f32', 'v4.f16', 'v2.f16x2') for c in ('s32', 'f32')]
    names += [(f'tld4.{k}.2d.{t}.f32', '.base', '2d', t, 'f32', k) for k in 'rgba' for t in ('v4.u32', 'v4.s32', 'v4.f32')]
    for name, detail, g, t, c, comp in names:
        n = COORDS[g]
        dest = [f'%h{i}' for i in range(4)] if t == 'v4.f16' else [f'%f{i}' for i in range(4)] if t == 'v4.f32' else [f'%r{i}' for i in range(2 if t == 'v2.f16x2' else 4)]
        for resident in (0, 1):
            for layer in (('r', 'f') if g in LAYERED and c == 'f32' else ('-',)):
                cs = [f'%r{10 + i}' if c == 's32' or (i == 0 and layer == 'r') else f'%f{10 + i}' for i in range(n)]
                for level in (('f', 'r') if detail == '.level' else ('-',)):
                    for gsize in ((1, 2, 4) if detail == '.grad' else (0,)):
                        for osize in (0, 1, 'b1', 2, 4):
                            for depth in (0, 1):
                                ops = [vec(dest) + ('|%p1' if resident else ''), '[%rd1, ' + vec(cs) + ']']
                                if detail == '.level': ops.append('%f20' if level == 'f' else '%r20')
                                if gsize: ops += [vec([f'%f{21 + i}' for i in range(gsize)]), vec([f'%f{25 + i}' for i in range(gsize)])]
                                if osize == 'b1': ops.append('{%r24}')
                                elif osize: ops.append(vec([f'%r{24 + i}' for i in range(osize)]))
                                if depth: ops.append('%f30')
                                yield (name, resident, osize, depth, layer, level, gsize), ', '.join(ops)
def check(item):
    key, ops = item
    with tempfile.NamedTemporaryFile('w', suffix='.ptx', delete=False) as f:
        f.write(ptx(key[0], ops))
    r = subprocess.run([PTXAS, '-arch=sm_121a', f.name, '-o', '/dev/null'], capture_output=True, text=True)
    os.unlink(f.name)
    return key, ops, r.returncode == 0
items = list(rows())
with cf.ThreadPoolExecutor(32) as pool, open(sys.argv[1], 'w') as out:
    n = 0
    for key, ops, ok in pool.map(check, items):
        n += ok
        out.write('\t'.join(map(str, key)) + f'\t{"+" if ok else "-"}\t{ops}\n')
print(n, 'of', len(items), 'layouts taken', file=sys.stderr)
