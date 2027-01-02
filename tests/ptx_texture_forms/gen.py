# SPDX-License-Identifier: Apache-2.0
"""gen.py > forms.inc: the reads of probe.cu. Each form is one asm statement. Forms with one group name are spellings that ptxas 13.5
compiles to the same texture instruction (usage.tsv): the GB10 must give them the same words. G is a number that ptxas drops."""
FORMS = []  # (group or '', texture, name, statement text, outputs kind, inputs)


def form(group, texture, inst, dtype, coords, after='', resident=False):
    FORMS.append((group, texture, inst, dtype, coords, after, resident))


def vec(*xs):
    return '{' + ', '.join(xs) + '}'


X, Y, Z, IX, IY, IZ, L = 'F:x', 'F:y', 'F:z', 'R:ix', 'R:iy', 'R:iz', 'R:layer'
OX, OY, OZ, G = 'R:ox', 'R:oy', 'R:oz', 'R:g'
LF, LI, C, C2, RC = 'F:lf', 'R:li', 'F:c', 'F:c2', 'R:rc'
DX, DY, DZ, EX, EY, EZ = 'F:dx0', 'F:dx1', 'F:dx2', 'F:dy0', 'F:dy1', 'F:dy2'
F4 = 'v4.f32'
# offsets: of each geometry its own components; the others are dropped
form('2d offset', 0, 'tex.2d', F4, vec(X, Y), ', ' + vec(OX, OY))
form('2d offset', 0, 'tex.base.2d', F4, vec(X, Y), ', ' + vec(OX, OY, G, G))
form('1d offset', 1, 'tex.1d', F4, vec(X), ', ' + vec(OX))
form('1d offset', 1, 'tex.1d', F4, vec(X), ', ' + vec(OX, G))
form('1d offset', 1, 'tex.1d', F4, vec(X), ', ' + vec(OX, G, G, G))
form('a1d offset', 2, 'tex.a1d', F4, vec(L, X), ', ' + vec(OX))
form('a1d offset', 2, 'tex.a1d', F4, vec(L, X), ', ' + vec(OX, G, G, G))
form('a2d offset', 3, 'tex.a2d', F4, vec(L, X, Y, Y), ', ' + vec(OX, OY))
form('a2d offset', 3, 'tex.a2d', F4, vec(L, X, Y, Y), ', ' + vec(OX, OY, G, G))
form('3d offset', 4, 'tex.3d', F4, vec(X, Y, Z, Z), ', ' + vec(OX, OY, OZ, OZ))
form('3d offset', 4, 'tex.3d', F4, vec(X, Y, Z, Z), ', ' + vec(OX, OY, OZ, G))
form('2d level offset', 0, 'tex.level.2d', F4, vec(X, Y), f', {LF}, ' + vec(OX, OY))
form('2d level offset', 0, 'tex.level.2d', F4, vec(X, Y), f', {LF}, ' + vec(OX, OY, G, G))
form('1d level offset', 1, 'tex.level.1d', F4, vec(X), f', {LF}, ' + vec(OX))
form('1d level offset', 1, 'tex.level.1d', F4, vec(X), f', R:lfbits, ' + vec(OX, G))
form('a1d level offset', 2, 'tex.level.a1d', F4, vec(L, X), f', {LF}, ' + vec(OX, G))
form('a2d level offset', 3, 'tex.level.a2d', F4, vec(L, X, Y, Y), f', {LF}, ' + vec(OX, OY, G, G))
form('3d level offset', 4, 'tex.level.3d', F4, vec(X, Y, Z, Z), f', {LF}, ' + vec(OX, OY, OZ, G))
form('2d grad offset', 0, 'tex.grad.2d', F4, vec(X, Y), ', ' + vec(DX, DY) + ', ' + vec(EX, EY) + ', ' + vec(OX, OY))
form('2d grad offset', 0, 'tex.grad.2d', F4, vec(X, Y), ', ' + vec(DX, DY) + ', ' + vec(EX, EY) + ', ' + vec(OX, OY, G, G))
form('a2d grad offset', 3, 'tex.grad.a2d', F4, vec(L, X, Y, Y), ', ' + vec(DX, DY) + ', ' + vec(EX, EY) + ', ' + vec(OX, OY, G, G))
form('3d grad offset', 4, 'tex.grad.3d', F4, vec(X, Y, Z, Z), ', ' + vec(DX, DY, DZ, DZ) + ', ' + vec(EX, EY, EZ, EZ) + ', ' + vec(OX, OY, OZ, OZ))
form('3d grad offset', 4, 'tex.grad.3d', F4, vec(X, Y, Z, Z), ', ' + vec(DX, DY, DZ, DZ) + ', ' + vec(EX, EY, EZ, EZ) + ', ' + vec(OX, OY, OZ, G))
for comp in 'rgba':
    form(f'tld4 {comp} offset', 11, f'tld4.{comp}.2d', F4, vec(X, Y), ', ' + vec(OX, OY))
    form(f'tld4 {comp} offset', 11, f'tld4.{comp}.2d', F4, vec(X, Y), ', ' + vec(OX, OY, G, G))
    form(f'tld4 {comp} offset', 11, f'tld4.{comp}.2d', F4, vec(X, Y), ', ' + vec(OX, OY) + f', {C}')
# a number after the coordinates is the value to compare with, which a texture of colors does not look at; one more number is dropped
form('2d compare', 0, 'tex.2d', F4, vec(X, Y))
form('2d compare', 0, 'tex.2d', F4, vec(X, Y), f', {C}')
form('2d compare', 0, 'tex.2d', F4, vec(X, Y), f', {RC}')
form('2d compare', 0, 'tex.2d', F4, vec(X, Y), f', {RC}, {C2}')
form('2d offset compare', 0, 'tex.2d', F4, vec(X, Y), ', ' + vec(OX, OY))
form('2d offset compare', 0, 'tex.2d', F4, vec(X, Y), ', ' + vec(OX, OY) + f', {C}')
form('a1d compare', 2, 'tex.level.a1d', F4, vec(L, X), f', {LF}')
form('a1d compare', 2, 'tex.level.a1d', F4, vec(L, X), f', {LF}, {RC}, {C2}')
form('cube compare', 6, 'tex.cube', F4, vec(X, Y, Z, Z))
form('cube compare', 6, 'tex.cube', F4, vec(X, Y, Z, Z), f', {RC}')
form('cube compare', 6, 'tex.cube', F4, vec(X, Y, Z, Z), f', {RC}, {C2}')
form('acube level compare', 10, 'tex.level.acube', F4, vec(L, X, Y, Z), f', {LF}')
form('acube level compare', 10, 'tex.level.acube', F4, vec(L, X, Y, Z), f', {LF}, {RC}, {C2}')
# whole coordinates, with and without offsets; a number after them is dropped
form('2d whole', 0, 'tex.2d', F4 + ':s32', vec(IX, IY))
form('2d whole', 0, 'tex.2d', F4 + ':s32', vec(IX, IY), f', {RC}')
form('2d whole offset', 0, 'tex.2d', F4 + ':s32', vec(IX, IY), ', ' + vec(OX, OY))
form('2d whole offset', 0, 'tex.2d', F4 + ':s32', vec(IX, IY), ', ' + vec(OX, OY, G, G))
form('', 4, 'tex.3d', F4 + ':s32', vec(IX, IY, IZ, IZ))
form('3d whole offset', 4, 'tex.3d', F4 + ':s32', vec(IX, IY, IZ, IZ), ', ' + vec(OX, OY, OZ, OZ))
form('3d whole offset', 4, 'tex.3d', F4 + ':s32', vec(IX, IY, IZ, G), ', ' + vec(OX, OY, OZ, G))
form('', 2, 'tex.a1d', F4 + ':s32', vec(L, IX))
form('a1d whole offset', 2, 'tex.a1d', F4 + ':s32', vec(L, IX), ', ' + vec(OX))
form('a1d whole offset', 2, 'tex.a1d', F4 + ':s32', vec(L, IX), ', ' + vec(OX, G, G, G))
form('', 3, 'tex.a2d', F4 + ':s32', vec(L, IX, IY, G))
form('', 3, 'tex.a2d', F4 + ':s32', vec(L, IX, IY, IY), ', ' + vec(OX, OY))
form('', 9, 'tex.1d', F4 + ':s32', vec(IX))
form('', 9, 'tex.1d', F4 + ':s32', vec(IX), ', ' + vec(OX))
form('', 5, 'tex.1d', F4 + ':s32', IX)
form('2d whole level', 0, 'tex.level.2d', F4 + ':s32', vec(IX, IY), f', {LI}')
form('', 0, 'tex.level.2d', F4 + ':s32', vec(IX, IY), f', {LI}, ' + vec(OX, OY))
form('', 1, 'tex.level.1d', F4 + ':s32', vec(IX), f', {LI}')
form('', 1, 'tex.level.1d', F4 + ':s32', vec(IX), f', {LI}, ' + vec(OX))
form('', 9, 'tex.level.1d', F4 + ':s32', vec(IX), f', {LI}')
form('', 5, 'tex.level.1d', F4 + ':s32', vec(IX), f', {LI}')
form('', 4, 'tex.level.3d', F4 + ':s32', vec(IX, IY, IZ, IZ), f', {LI}, ' + vec(OX, OY, OZ, OZ))
form('', 2, 'tex.level.a1d', F4 + ':s32', vec(L, IX), f', {LI}, ' + vec(OX, G))
form('', 3, 'tex.level.a2d', F4 + ':s32', vec(L, IX, IY, IY), f', {LI}')
form('', 0, 'tex.grad.2d', F4 + ':s32', vec('R:xbits', 'R:ybits'), ', ' + vec(DX, DY) + ', ' + vec(EX, EY))
form('', 0, 'tex.grad.2d', F4 + ':s32', vec('R:xbits', 'R:ybits'), ', ' + vec(DX, DY) + ', ' + vec(EX, EY) + ', ' + vec(OX, OY))
form('', 3, 'tex.grad.a2d', F4 + ':s32', vec(L, 'R:xbits', 'R:ybits', G), ', ' + vec(DX, DY) + ', ' + vec(EX, EY) + ', ' + vec(OX, OY))
form('', 4, 'tex.grad.3d', F4 + ':s32', vec('R:xbits', 'R:ybits', 'R:zbits', G), ', ' + vec(DX, DY, DZ, DZ) + ', ' + vec(EX, EY, EZ, EZ))
# other result types and the predicate
form('', 7, 'tex.2d', 'v4.u32', vec(X, Y), ', ' + vec(OX, OY))
form('', 7, 'tex.2d', 'v4.u32:s32', vec(IX, IY), ', ' + vec(OX, OY))
form('', 8, 'tex.2d', 'v4.s32:s32', vec(IX, IY), ', ' + vec(OX, OY, G, G))
form('', 8, 'tex.level.2d', 'v4.s32:s32', vec(IX, IY), f', {LI}')
form('', 0, 'tex.2d', 'v4.f16', vec(X, Y), ', ' + vec(OX, OY))
form('', 0, 'tex.2d', 'v2.f16x2:s32', vec(IX, IY), ', ' + vec(OX, OY))
form('', 7, 'tld4.g.2d', 'v4.u32', vec(X, Y), ', ' + vec(OX, OY))
form('', 3, 'tex.a2d', F4, vec(L, X, Y, Y), ', ' + vec(OX, OY), True)
form('', 3, 'tex.a2d', F4 + ':s32', vec(L, IX, IY, IY), ', ' + vec(OX, OY), True)
form('', 4, 'tex.level.3d', 'v4.f16:s32', vec(IX, IY, IZ, IZ), f', {LI}, ' + vec(OX, OY, OZ, OZ), True)

VALUES = {'x': 'q.x', 'y': 'q.y', 'z': 'q.z', 'ix': 'q.ix', 'iy': 'q.iy', 'iz': 'q.iz', 'layer': 'q.layer', 'ox': 'q.ox', 'oy': 'q.oy', 'oz': 'q.oz',
          'g': 'q.g', 'lf': 'q.lf', 'lfbits': '__float_as_uint(q.lf)', 'li': 'q.li', 'c': 'q.c', 'c2': 'q.c2', 'rc': 'q.rc', 'xbits': '__float_as_uint(q.x)',
          'ybits': '__float_as_uint(q.y)', 'zbits': '__float_as_uint(q.z)', **{f'd{a}{i}': f'q.d{a}[{i}]' for a in 'xy' for i in range(3)}}


def statement(texture, inst, dtype, coords, after, resident):
    dtype, _, ctype = dtype.partition(':')
    count = 2 if dtype == 'v2.f16x2' else 4
    kind = 'h' if dtype == 'v4.f16' else 'f' if dtype == 'v4.f32' else 'r'
    outs = [f'"={kind}"({kind}[{i}])' for i in range(count)] + ['"=r"(p)'] * resident
    ins = ['"l"(t)']
    seen = {}

    def operand(m):
        key = m.group(0)
        if key not in seen:
            letter, name = key.split(':')
            ins.append(f'"{letter.lower()}"({VALUES[name]})')
            seen[key] = f'%{len(outs) + len(ins) - 1}'
        return seen[key]
    import re
    body = re.sub(r'[FR]:\w+', operand, f'[%{len(outs)}, {coords}]{after}')
    dest = '{' + ', '.join(f'%{i}' for i in range(count)) + '}' + ('|q' * resident)
    text = f'{inst}.{dtype}.{ctype or "f32"} {dest}, {body}'
    text = f'{{ .reg .pred q; {text}; selp.b32 %{count}, 1, 0, q; }}' if resident else text + ';'
    return f'asm volatile("{text}" : {", ".join(outs)} : {", ".join(ins)});', text


if __name__ == '__main__':
    out = ['// SPDX-License-Identifier: Apache-2.0', '// Written by gen.py: do not change.', f'constexpr int kForms = {len(FORMS)};']
    out.append('static const int kTexture[kForms] = {' + ', '.join(str(f[1]) for f in FORMS) + '};')
    out.append('static const char* const kGroup[kForms] = {' + ', '.join(f'"{f[0]}"' for f in FORMS) + '};')
    names = [statement(*f[1:])[1].replace('"', '') for f in FORMS]
    out.append('static const char* const kText[kForms] = {\n' + ''.join(f'  "{n}",\n' for n in names) + '};')
    out.append('__device__ inline void read(int form, unsigned long long t, const Query& q, unsigned* out) {\n  float f[4] = {};\n  unsigned r[4] = {}, p = 1;\n  unsigned short h[4] = {};\n  switch (form) {')
    for i, f in enumerate(FORMS):
        s, _ = statement(*f[1:])
        dtype = f[3].split(':')[0]
        out.append(f'    case {i}: {{ {s} for (int i = 0; i < 4; ++i) out[i] = {"h[i]" if dtype == "v4.f16" else "__float_as_uint(f[i])" if dtype == "v4.f32" else "r[i]"}; break; }}')
    out.append('  }\n  out[4] = p;\n}')
    print('\n'.join(out))
