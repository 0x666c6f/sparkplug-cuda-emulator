# SPDX-License-Identifier: Apache-2.0
"""The 100 LOADS spellings (.u32 and one .b32 hint form, scalar and no_allocate v4) in 64-bit registers, held to a GB10.

    check.py build CC LIBRARY OPT       the spellings of spellings.txt taken in 64-bit registers and the .v8 ones still
                                        refused; loads.cu translated and run = the GB10 (gb10.json) and the model of
                                        tests/ptx_wide_registers/oracle.py; the address mutant changes one record, as on
                                        the GB10; zero extension that leaves the upper half set, or that sign-extends,
                                        is detected
    check.py installed BUILD CONFIG CC  the same source built from a relocated install = the GB10 and the model"""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WIDE = HERE.parent / 'ptx_wide_registers'
sys.path.insert(0, str(WIDE))
import forms  # noqa: E402  (tests/ptx_wide_registers)
import oracle  # noqa: E402  (tests/ptx_wide_registers)

GEN = runpy.run_path(str(HERE / 'generate.py'))
RECORD = 64
ANCHOR = '  for (unsigned i = 0; i < N; ++i) wide.v[i] = narrow.v[i];\n'
# Wrong zero extensions in a copy of the headers: the upper half left set, and sign extension.
FAULTS = (('upper half set', ANCHOR.replace('narrow.v[i];', 'narrow.v[i] | 0xffffffff00000000ull;')),
          ('sign-extended', ANCHOR.replace('narrow.v[i];', 'uint64_t(int64_t(int32_t(narrow.v[i])));')))


def need(condition, message):
    if not condition:
        sys.exit(f'FAIL {message}')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inventory():
    check = runpy.run_path(str(WIDE / 'check.py'), run_name='wide_check')
    t = runpy.run_path(str(ROOT / 'tools' / 'inline_ptx.py'))
    spellings = GEN['spellings']()
    need(len(spellings) == len(set(spellings)) == 100, 'spellings.txt does not list 100 distinct spellings')
    need(set(spellings) <= set(forms.candidates()), 'a spelling is not a 32-bit candidate of tests/ptx_wide_registers')
    need(all(s.endswith(('.u32', '.b32')) and not s.startswith(forms.ORDERED) for s in spellings), 'not an unsigned plain spelling')

    def refusal(op):
        try:
            t['translate'](check['statement'](op), True)
        except t['Refuse'] as error:
            return str(error)
        return None

    late = [s for s in spellings if refusal(s) is not None]
    need(not late, f'refused in a 64-bit register: {late[:5]}')
    # ptxas 13.5 cannot compile a .v8 of 32-bit elements into 64-bit registers (C7907): the .v8 entries of LOADS stay
    # refused by name there. (The .v8 spellings of the cache-operator path are another lowering: tests/ptx_wide_registers.)
    v8 = sorted(op for op, shape in t['LOADS'].items() if shape == ('r', 8))
    need(v8, 'no .v8 entry in LOADS')
    for s in v8:
        said = refusal(s)
        need(said and f'unsupported PTX {s}:' in said, f'{s} was not refused by name: {said}')
    return spellings, len(v8)


def build(work, flags, library, source, include):
    raw, low, binary = work / 'raw.ii', work / 'low.ii', work / 'run'
    for name in ('common.h', 'run.cu'):
        shutil.copy(WIDE / name, work)
    subprocess.run([*flags, '-I', include, '-I', include / 'include', '-x', 'c++', '-E', '-P',
                    '-DCUDA_EMULATOR_TRANSLATE_PTX', f'-DWIDE="{source.name}"', work / 'run.cu', '-o', raw],
                   cwd=work, check=True, timeout=300)
    subprocess.run([sys.executable, '-IB', ROOT / 'tools' / 'inline_ptx.py', raw, '-o', low, '--strict'], cwd=work,
                   check=True, timeout=300)
    subprocess.run([*flags, '-I', include, '-I', include / 'include', low, library, '-o', binary], cwd=work,
                   check=True, timeout=900)
    (work / 'wide.bin').unlink(missing_ok=True)
    subprocess.run([binary], cwd=work, check=True, timeout=300)
    return (work / 'wide.bin').read_bytes()


def flags_for(cc, opt):
    return [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
            '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread']


def sources(gold, work):
    for name, extra in (('loads.cu', []), ('mutant.cu', ['mutant'])):
        subprocess.run([sys.executable, '-IB', HERE / 'generate.py', work / name, *extra], check=True, timeout=120)
        need(sha((work / name).read_bytes()) == gold['sources'][name], f'{name} differs from the GB10 source')
    for name in ('common.h', 'run.cu'):
        need(sha((WIDE / name).read_bytes()) == gold['sources'][name], f'{name} differs from the GB10 source')


def build_mode(cc, library, opt):
    gold = json.loads((HERE / 'gb10.json').read_text())
    spellings, v8 = inventory()
    library, flags = str(Path(library).resolve()), flags_for(cc, opt)
    with tempfile.TemporaryDirectory(prefix='loads-wide-') as path:
        work = Path(path)
        sources(gold, work)
        normal = build(work, flags, library, work / 'loads.cu', ROOT / 'emu')
        need(normal == oracle.records(spellings), 'a record differs from the independent model')
        need(sha(normal) == gold['normal'], 'records differ from the GB10')
        mutant = build(work, flags, library, work / 'mutant.cu', ROOT / 'emu')
        need(sha(mutant) == gold['mutant'], 'mutant records differ from the GB10')
        changed = [j for j in range(len(spellings)) if normal[RECORD * j:RECORD * (j + 1)] != mutant[RECORD * j:RECORD * (j + 1)]]
        need(changed == [GEN['mutant_index'](spellings)], changed)
        shown = []
        for name, wrong in FAULTS:
            faulty = work / f'emu-{len(shown)}'
            shutil.copytree(ROOT / 'emu', faulty)
            header = faulty / 'ptx_inline.h'
            text = header.read_text()
            need(text.count(ANCHOR) == 1, 'fault anchor')
            header.write_text(text.replace(ANCHOR, wrong))
            bad = build(work, flags, library, work / 'loads.cu', faulty)
            rows = sum(normal[RECORD * j:RECORD * (j + 1)] != bad[RECORD * j:RECORD * (j + 1)] for j in range(len(spellings)))
            need(rows and sha(bad) != gold['normal'], f'a zero extension with the {name} was not detected')
            shown.append(f'{name}: {rows} records')
    print(f'{len(spellings)} LOADS spellings in 64-bit registers: {len(normal):,} bytes equal to the GB10 and to the '
          f'model; {v8} .v8 spellings still refused by name; address mutant: record {changed[0]} only; faults: '
          f'{"; ".join(shown)}')


def installed_mode(build_dir, config, cc):
    gold = json.loads((HERE / 'gb10.json').read_text())
    spellings = GEN['spellings']()
    with tempfile.TemporaryDirectory(prefix='loads-wide-installed-') as path:
        work = Path(path)
        stage, package = work / 'stage', work / 'relocated package'
        subprocess.run(['cmake', '--install', build_dir, '--config', config or 'Release', '--prefix', stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob('lib*/libcuda_emulator_sim.a'))
        headers = list(package.rglob('ptx_inline.h'))
        need(len(archives) == len(headers) == 1, 'the install has one library and one ptx_inline.h')
        sources(gold, work)
        data = build(work, flags_for(cc, '2'), archives[0], work / 'loads.cu', headers[0].parent)
        need(data == oracle.records(spellings), 'installed: a record differs from the independent model')
        need(sha(data) == gold['normal'], 'installed: records differ from the GB10')
    print(f'{len(spellings)} LOADS spellings in 64-bit registers from the relocated install equal to the GB10 and to '
          'the model')


def main():
    if len(sys.argv) == 5 and sys.argv[1] == 'build':
        build_mode(*sys.argv[2:])
    elif len(sys.argv) == 5 and sys.argv[1] == 'installed':
        installed_mode(*sys.argv[2:])
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    os.environ.pop('CUDA_EMU_BLOCK_ORDER', None)
    main()
