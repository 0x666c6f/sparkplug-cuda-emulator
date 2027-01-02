# SPDX-License-Identifier: Apache-2.0
"""ldu from inline PTX, held to a GB10 (gb10.json; gpuq gate in README.md).

    check.py build CC LIBRARY OPT       the translator's forms against forms.py, spellings and operands it must
                                        refuse, run.cu translated and run at both shifts = the GB10 and the model,
                                        each form seen by the shift control, two faults in the translator detected,
                                        three stops outside the definition of ldu
    check.py installed BUILD CONFIG CC  the same run.cu built from a relocated install = the GB10 and the model"""
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import forms  # noqa: E402
import generate as g  # noqa: E402
import oracle  # noqa: E402

# ptxas 13.5 refuses these for sm_121a (EMU-PTX-NC-ASYNC-AUDIT-01): v4 of 64-bit types, vectors of b128, every v8.
REFUSED = ('ldu.global.v4.b64', 'ldu.v4.f64', 'ldu.global.v2.b128', 'ldu.v4.b128', 'ldu.global.v8.u32', 'ldu.v8.b16')
# Operands the translator must refuse: a 32-bit address register, an immediate address, a narrower register than the
# type, a displacement past 32 bits.
BAD_OPERANDS = (('ldu.global.u32 %0, [%1];', '"=r"(x)', ' : "r"(a)'),
                ('ldu.global.u32 %0, [64];', '"=r"(x)', ''),
                ('ldu.global.u64 %0, [%1];', '"=r"(x)', ' : "l"(p)'),
                ('ldu.u32 %0, [%1+4294967296];', '"=r"(x)', ' : "l"(p)'))
# Wrong lowerings in a copy of the translator: every element zero-extended, and the displacement dropped.
FAULTS = (("{width}, {n}, {str(signed).lower()}, '", "{width}, {n}, false, '"),
          ("        ptr = self.global_nc_address(args[1])\n        items = [args[0]] if n == 1",
           "        ptr = self.global_nc_address(args[1].split('+')[0].strip() + (']' if '+' in args[1] else ''))\n"
           "        items = [args[0]] if n == 1"))
STOPS = (('divergent', 'ldu: the lanes that run it together read different addresses'),
         ('misaligned', 'ldu: the address is not a multiple of the size'),
         ('written', 'no weight'))


def need(condition, message):
    if not condition:
        sys.exit(f'FAIL {message}')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def refusal(t, text, outs, ins):
    try:
        t['translate'](f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile({json.dumps(text)} : {outs}{ins});',
                       True)
    except t['Refuse'] as error:
        return str(error)
    return None


def inventory(t):
    table = t['UNIFORM_LOADS']
    listed = forms.forms()
    need(len({op for op, *_ in listed}) == len(listed) == 78, 'forms.py does not have 78 distinct spellings')
    need(set(table) == {op for op, *_ in listed}, sorted(set(table) ^ {op for op, *_ in listed})[:5])
    for op, n, ty, w in listed:
        need(table[op] == (n, ty, w, ty[0] == 's', '.global' in op), f'{op}: {table[op]}')
    for op in REFUSED:
        said = refusal(t, f'{op} %0, [%1];', '"=r"(x)', ' : "l"(p)')
        need(said and f'unsupported PTX {op}:' in said, f'{op} was not refused by name: {said}')
    for text, outs, ins in BAD_OPERANDS:
        need(refusal(t, text, outs, ins), f'{text} was taken')


def translate(tool, compiler, includes, library, opt, work, name):
    raw, low, exe = work / f'{name}.ii', work / f'{name}.low.ii', work / name
    subprocess.run([compiler, '-x', 'c++', '-E', '-P', '-std=c++17', '-DCUDA_EMULATOR_TRANSLATE_PTX',
                    f'-DFORMS="{work / "forms.inc"}"', *[f'-I{i}' for i in includes], HERE / 'run.cu', '-o', raw],
                   check=True, timeout=300)
    text, report = runpy.run_path(str(tool))['translate'](raw.read_text(), strict=True)
    need(not report['refused'], report['refused'])
    need(all(report['lowered'].get(op, 0) >= 1 for op, *_ in g.FORMS), 'a form was not lowered')
    low.write_text(text)
    subprocess.run([compiler, f'-O{opt}', '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE',
                    '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', *[f'-I{i}' for i in includes], low,
                    library, '-o', exe], check=True, timeout=900)
    return exe


def output(exe, work, *argv):
    path = work / 'out.bin'
    path.unlink(missing_ok=True)
    subprocess.run([exe, path, *argv], check=True, timeout=300, stdout=subprocess.DEVNULL)
    return path.read_bytes()


def form_bytes(data, j):
    return b''.join(data[(t * g.COUNT + j) * g.RECORD:][:g.RECORD] for t in range(g.THREADS))


def gb10_check(gold, normal, shifted, what):
    need(normal == oracle.records(0), f'{what}: shift 0 differs from the model')
    need(shifted == oracle.records(1), f'{what}: shift 1 differs from the model')
    need(sha(normal) == gold['shift0'], f'{what}: shift 0 differs from the GB10')
    need(sha(shifted) == gold['shift1'], f'{what}: shift 1 differs from the GB10')


def sources(gold, work):
    subprocess.run([sys.executable, '-IB', HERE / 'generate.py', work / 'forms.inc'], check=True, timeout=120)
    need(sha((work / 'forms.inc').read_bytes()) == gold['sources']['forms.inc'], 'forms.inc differs from the GB10 source')
    need(sha((HERE / 'run.cu').read_bytes()) == gold['sources']['run.cu'], 'run.cu differs from the GB10 source')


def build_mode(compiler, library, opt):
    gold = json.loads((HERE / 'gb10.json').read_text())
    tool = ROOT / 'tools' / 'inline_ptx.py'
    library = str(Path(library).resolve())
    includes = [ROOT / 'emu', ROOT / 'emu' / 'include']
    inventory(runpy.run_path(str(tool)))
    need(all(8 * (n - 1) + oracle.REGISTER[forms.kind(j, ty, w)] <= g.RECORD
             for j, (_, n, ty, w) in enumerate(g.FORMS)), 'a register does not fit in its record')
    with tempfile.TemporaryDirectory(prefix='ldu-') as path:
        work = Path(path)
        sources(gold, work)
        exe = translate(tool, compiler, includes, library, opt, work, 'run')
        normal, shifted = output(exe, work, '0'), output(exe, work, '1')
        gb10_check(gold, normal, shifted, 'build tree')
        unseen = [g.FORMS[j][0] for j in range(g.COUNT) if form_bytes(normal, j) == form_bytes(shifted, j)]
        need(not unseen, f'the shift control does not change {unseen[:5]}')
        caught = []
        source = tool.read_text()
        for number, (anchor, wrong) in enumerate(FAULTS, 1):
            need(source.count(anchor) == 1, f'fault {number} anchor')
            faulty = work / f'inline_ptx_fault{number}.py'
            faulty.write_text(source.replace(anchor, wrong))
            exe_bad = translate(faulty, compiler, includes, library, opt, work, f'fault{number}')
            done = subprocess.run([exe_bad, work / 'bad.bin', '0'], capture_output=True, text=True, timeout=300)
            if done.returncode != 0:  # an access the fault moved stops, in ldu or off the read-only input: detected
                need(done.returncode == -signal.SIGABRT and ('ldu' in done.stderr or 'no weight' in done.stderr),
                     done.stderr[-300:])
                caught.append('a stop')
                continue
            bad = (work / 'bad.bin').read_bytes()
            changed = [j for j in range(g.COUNT) if form_bytes(bad, j) != form_bytes(normal, j)]
            need(changed and sha(bad) != gold['shift0'], f'fault {number} was not detected')
            caught.append(f'{len(changed)} forms')
        for case, reason in STOPS:
            done = subprocess.run([exe, work / 'stop.bin', '0', case], capture_output=True, text=True, timeout=120)
            need(done.returncode == -signal.SIGABRT and reason in done.stderr,
                 f'{case}: {done.returncode} {done.stderr[-300:]}')
    print(f'{g.COUNT} ldu spellings ({len(normal):,} bytes per run) equal to the GB10 and to the model at both shifts; '
          f'the shift changes the bytes of every form; {len(REFUSED)} spellings and {len(BAD_OPERANDS)} operand shapes '
          f'refused; zero extension detected in {caught[0]}, a dropped displacement in {caught[1]}; '
          f'{len(STOPS)} stops outside the definition of ldu')


def installed_mode(build, config, compiler):
    gold = json.loads((HERE / 'gb10.json').read_text())
    with tempfile.TemporaryDirectory(prefix='ldu-installed-') as path:
        work = Path(path)
        stage, package = work / 'stage', work / 'relocated package'
        subprocess.run(['cmake', '--install', build, '--config', config or 'Release', '--prefix', stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob('lib*/libcuda_emulator_sim.a'))
        headers = list(package.rglob('ptx_inline.h'))
        need(len(archives) == len(headers) == 1, 'the install has one library and one ptx_inline.h')
        include = headers[0].parent
        sources(gold, work)
        exe = translate(ROOT / 'tools' / 'inline_ptx.py', compiler, [include, include / 'include'], archives[0], '2',
                        work, 'run')
        gb10_check(gold, output(exe, work, '0'), output(exe, work, '1'), 'installed')
    print(f'{g.COUNT} ldu spellings from the relocated install equal to the GB10 and to the model at both shifts')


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
