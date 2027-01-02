# SPDX-License-Identifier: Apache-2.0
"""stacksave, stackrestore and alloca of inline PTX against a GB10. README.md says what each part holds.

check.py properties|stops|faults|statements CXX LIBRARY"""
import re
import resource
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-O1', '-w', '-pthread', '-ffp-contract=off', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-DCUDA_EMU_ATOMICS',
         f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}', '-include', 'nvcc.h', '-include', 'ptx_traps.h']
GB10 = (HERE / 'gb10.txt').read_text()
STOPS = {0: 'alloca of more bytes, or a larger alignment, than the 1024 bytes of stack of a thread: a GB10 ends the kernel with error 700 when the memory is used',
         1: 'alloca of more bytes, or a larger alignment, than the 1024 bytes of stack of a thread: a GB10 ends the kernel with error 700 when the memory is used',
         2: 'stackrestore of a value that no stacksave of this lane gave: PTX leaves it undefined'}
FAULTS = {  # changes of tools/inline_ptx.py, and the properties that must then fail, or the words of the stop that must end the program
    'alignment not kept': ("            align = max(align, 8)  # the least that PTX guarantees\n", "            align = 8\n", {2, 4, 21}),
    'stacksave.u32 of the upper half': ("        number = (lambda x: f'::uint32_t({x})') if kind == 'r'", "        number = (lambda x: f'::uint32_t(::uint64_t({x}) >> 32)') if kind == 'r'",
                                        'of a number that is no place in the local memory of this lane'),
    'stackrestore that does nothing': ("            self.code.append(f'{ns}restore({self.read(args[0], kind)}, {str(kind == \"r\").lower()});')",
                                       "            self.code.append(f'(void){self.read(args[0], kind)};')",
                                       'alloca of more bytes, or a larger alignment, than the 1024 bytes of stack of a thread'),
}


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=600, **more)


def build(work, name='stack', tool=ROOT / 'tools/inline_ptx.py'):
    raw, low, out = work / f'{name}.raw.ii', work / f'{name}.ii', work / name
    run(sys.argv[2], *FLAGS, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / 'stack.cu', '-o', raw, check=True)
    run(sys.executable, '-IB', tool, raw, '-o', low, '--strict', check=True)
    run(sys.argv[2], *FLAGS[:-4], '-x', 'c++', low, '-x', 'none', Path(sys.argv[3]).resolve(), '-o', out, check=True)
    return out


def properties(work):
    got = run(build(work), stdout=subprocess.PIPE, text=True, check=True).stdout
    assert got == GB10, [x for x in zip(GB10.splitlines(), got.splitlines()) if x[0] != x[1]]
    print(f'{len(got.splitlines()) - 1} properties, each for all 32 threads, as on the GB10')


def stops(work):
    program = build(work)
    for c, words in STOPS.items():
        done = run(program, 'stop', c, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert done.returncode < 0 and words in done.stderr, (c, done.stderr[-300:])
    print(f'{len(STOPS)} cases stop with their reason: two that a GB10 ends with 700 (gate 2804), one that PTX leaves undefined')


def faults(work):
    source = (ROOT / 'tools/inline_ptx.py').read_text()
    for i, (what, (old, new, failing)) in enumerate(FAULTS.items()):
        assert source.count(old) == 1, what
        tool = work / f'inline_ptx{i}.py'
        tool.write_text(source.replace(old, new))
        done = run(build(work, f'fault{i}', tool), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if isinstance(failing, str):
            assert done.returncode < 0 and failing in done.stderr, (what, done.returncode, done.stderr[-300:])
            print(f'{what}: the program stops: {failing}')
            continue
        lines = done.stdout.splitlines()
        wrong = {int(m[1]) for line in lines if (m := re.fullmatch(r'property (\d+): (\d+) of 32', line)) and m[2] != '32'}
        assert failing <= wrong, (what, wrong)
        print(f'{what}: properties {sorted(wrong)} fail')


def statements(_):
    """The 40 spellings that ptxas 13.5 takes for an sm_121a are taken, and the ones beside them that it refuses are refused"""
    tool = runpy.run_path(str(ROOT / 'tools/inline_ptx.py'))
    count = {'+': 0, '-': 0}
    for line in (HERE / 'statements.txt').read_text().splitlines():
        mark, text = line.split(' ', 1)
        kinds = []

        def number(m):
            kinds.append('l' if m[0] == 'l1' else 'r')
            return f'%{len(kinds) - 1}'
        body = re.sub(r'\b(l1|r1)\b', number, text)
        out = [] if text.startswith('stackrestore') or not kinds else [0]
        ends = [', '.join(f'"={kinds[i]}"(x)' for i in out), ', '.join(f'"{k}"(x)' for i, k in enumerate(kinds) if i not in out)]
        try:
            tool['translate'](f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile("{body}" : {ends[0]} : {ends[1]});', True)
            said = '+'
        except tool['Refuse']:
            said = '-'
        assert said == mark, line
        count[mark] += 1
    print(f'{sum(count.values())} statements: {count["+"]} taken as by ptxas, {count["-"]} refused as by ptxas')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix='ptx-stack-') as folder:
        {'properties': properties, 'stops': stops, 'faults': faults, 'statements': statements}[sys.argv[1]](Path(folder))
