# SPDX-License-Identifier: Apache-2.0
"""tex and tld4 of inline PTX with texel offsets, whole coordinates and every operand layout that ptxas 13.5 takes for an sm_121a, against a GB10.
README.md says what each part holds.

check.py modes|forms|stops|faults|statements CXX LIBRARY"""
import collections
import lzma
import re
import resource
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-w', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', '-DCUDA_EMU_ENABLE_TEXTURES',
         f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}', '-include', 'nvcc.h', '-include', 'ptx_traps.h', '-include', str(HERE / 'launch.h')]
LINEAR_MEMORY = 68  # tex.level.1d with whole coordinates on linear memory: it stops (gb10_form68.txt has what a GB10 gives)
FAULTS = {  # changes of tools/inline_ptx.py, and the part that must then fail
    'offsets the other way': ("            offset = '{' + ', '.join(words[:used] + ['0'] * (3 - used)) + '}'\n",
                              "            offset = '{' + ', '.join(['-' + w for w in words[:used]] + ['0'] * (3 - used)) + '}'\n", 'modes'),
    'offsets from the last components': ("            offset = '{' + ', '.join(words[:used] + ['0'] * (3 - used)) + '}'\n",
                                         "            offset = '{' + ', '.join(words[-used:] + ['0'] * (3 - used)) + '}'\n", 'forms'),
    'the layer of whole coordinates from the last one': ('            layer = texel[0] if layered else \'0\'\n', '            layer = texel[-1] if layered else \'0\'\n', 'forms'),
    'a whole level as the bits of FP32': ("            level = f'float(::int32_t({self.word(level)}))' if whole else real(level)\n", '            level = real(level)\n', 'forms'),
}


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=900, **more)


def build(work, source, name, tool=ROOT / 'tools/inline_ptx.py'):
    """A .cu file through the translator: its launches kernel<<<blocks, threads>>>(...) become cuda_emu_launch_of (launch.h)"""
    raw, low, out = work / f'{name}.raw.ii', work / f'{name}.ii', work / name
    run(sys.argv[2], *FLAGS, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', source, '-o', raw, check=True)
    raw.write_text(re.sub(r'(\b[\w:]+(?:<[^<>;()]*>)?)<<<(.*?)>>>\(', r'::cuda_emu_launch_of(\1, \2)(', raw.read_text()))
    run(sys.executable, '-IB', tool, raw, '-o', low, '--strict', check=True)
    run(sys.argv[2], *FLAGS[:-6], '-O1', '-x', 'c++', low, '-x', 'none', Path(sys.argv[3]).resolve(), '-ldl', '-o', out, check=True)
    return out


def modes(work, tool=ROOT / 'tools/inline_ptx.py'):
    """tests/texture_modes/modes.cu as it is, through the translator: its 1,200 digests of offsets and whole coordinates, as the GB10 gave them"""
    gb10 = (ROOT / 'tests/texture_modes/gb10.txt').read_text()
    done = run(build(work, ROOT / 'tests/texture_modes/modes.cu', 'modes', tool), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if tool != ROOT / 'tools/inline_ptx.py':
        return done.returncode != 0 or done.stdout != gb10
    assert done.returncode == 0 and done.stdout == gb10, [x for x in zip(gb10.splitlines(), done.stdout.splitlines()) if x[0] != x[1]][:3]
    print(f'{len(gb10.splitlines())} cases of tests/texture_modes through inline PTX, with the digests of the GB10')


def digest(words):
    d = 0xCBF29CE484222325
    for w in words:
        for b in range(4):
            d = ((d ^ (w >> 8 * b & 0xff)) * 0x100000001B3) % 2 ** 64
    return d


def lines():
    return [re.fullmatch(r'(\d+) (.*)\|(.*)\|(-?\d+) ([0-9a-f]{16})', l).groups() for l in (HERE / 'gb10.txt').read_text().splitlines()]


def forms(work, tool=ROOT / 'tools/inline_ptx.py'):
    """The 86 forms of probe.cu: the GB10's digest of each but form 68, and on the GB10 one digest for the spellings of a group"""
    rows = lines()
    groups = collections.defaultdict(set)
    for n, group, text, error, d in rows:
        assert error == '0', n
        if group:
            groups[group].add(d)
    assert all(len(g) == 1 for g in groups.values()), 'on the GB10, the spellings of a group read the same'
    program = build(work, HERE / 'probe.cu', 'probe', tool)
    wrong = []
    for n, group, text, error, d in rows:
        if int(n) == LINEAR_MEMORY:
            continue
        done = run(program, n, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        words = [int(x, 16) if i < 4 else int(x) for line in done.stdout.splitlines() for i, x in enumerate(line.split()[1:])]
        if done.returncode or len(words) != 320 or f'{digest(words):016x}' != d:
            wrong.append(n)
    if tool != ROOT / 'tools/inline_ptx.py':
        return wrong
    assert not wrong, wrong
    print(f'{len(rows) - 1} forms as on the GB10, in {len(groups)} groups of spellings that read the same there')


def stops(work):
    """tex.level.1d with whole coordinates on linear memory stops: a GB10 gives the first texel below 0, which texture.cpp does not have"""
    program = build(work, HERE / 'probe.cu', 'probe')
    done = run(program, LINEAR_MEMORY, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert done.returncode < 0 and 'tex.level.1d with whole coordinates on linear memory is not there' in done.stderr, done.stderr[-300:]
    gb10 = [line.split() for line in (HERE / 'gb10_form68.txt').read_text().splitlines()]
    assert len(gb10) == 64 and any(w[1] != '00000000' for w in gb10), 'what the GB10 gives is not 0'
    print('tex.level.1d.s32 on linear memory stops, where a GB10 reads texels')


def statement(name, ops):
    """An asm statement of CUDA for a PTX statement with registers %rdN, %fN, %rN, %hN and %p1 (matrix.tsv)"""
    kinds = {'rd': 'l', 'f': 'f', 'r': 'r', 'h': 'h'}
    dest = re.match(r'\{([^}]*)\}(\|%p1)?', ops)
    outs, resident = dest[1].split(', '), bool(dest[2])
    mapping = {r: f'%{i}' for i, r in enumerate(outs)}
    ends = [[f'"={kinds[re.match(r"%([a-z]+)", r)[1]]}"(o{i})' for i, r in enumerate(outs)] + ['"=r"(p)'] * resident, []]
    for r in dict.fromkeys(re.findall(r'%[a-z]+\d+', ops)):
        if r not in mapping and r != '%p1':
            mapping[r] = f'%{len(outs) + resident + len(ends[1])}'
            ends[1].append(f'"{kinds[re.match(r"%([a-z]+)", r)[1]]}"(i{len(ends[1])})')
    text = f'{name} ' + re.sub(r'%[a-z]+\d+', lambda m: mapping.get(m[0], 'q'), ops)
    text = f'{{ .reg .pred q; {text}; selp.b32 %{len(outs)}, 1, 0, q; }}' if resident else text + ';'
    return f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile("{text}" : {", ".join(ends[0])} : {", ".join(ends[1])});'


def statements(_):
    """All 10,440 layouts of matrix.py: the translator takes the 2,412 that ptxas takes, but for 260 that stay refused with their reason, and no other"""
    tool = runpy.run_path(str(ROOT / 'tools/inline_ptx.py'))
    count = collections.Counter()
    for line in lzma.decompress((HERE / 'matrix.tsv.xz').read_bytes()).decode().splitlines():
        name, resident, osize, depth, layer, level, gsize, mark, ops = line.split('\t')
        try:
            tool['translate'](statement(name, ops), True)
            taken, why = True, ''
        except tool['Refuse'] as e:
            taken, why = False, str(e)
        # what stays refused: a value to compare with or a number after the coordinates of .grad, which needs a GB10 measurement (Emu Texture),
        # and derivatives of two components for a cubemap, which ptxas takes and nothing has measured
        kept = '.grad' in name and (depth == '1' or osize == '1') or '.grad' in name and 'cube' in name and gsize == '2'
        expect = mark == '+' and not kept
        assert taken == expect, (line, why)
        count[mark, taken] += 1
    print(f'{sum(count.values())} layouts: ptxas takes {count["+", True] + count["+", False]}, the translator {count["+", True]} of them and none other; '
          f'{count["+", False]} stay refused with their reason')


def faults(work):
    source = (ROOT / 'tools/inline_ptx.py').read_text()
    for i, (what, (old, new, part)) in enumerate(FAULTS.items()):
        assert source.count(old) == 1, what
        tool = work / f'inline_ptx{i}.py'
        tool.write_text(source.replace(old, new))
        found = modes(work, tool) if part == 'modes' else forms(work, tool)
        assert found, what
        print(f'{what}: {part} fail' + (f' (forms {", ".join(found[:6])}{" ..." if len(found) > 6 else ""})' if part == 'forms' else ''))


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix='ptx-texture-forms-') as folder:
        {'modes': modes, 'forms': forms, 'stops': stops, 'faults': faults, 'statements': statements}[sys.argv[1]](Path(folder))
