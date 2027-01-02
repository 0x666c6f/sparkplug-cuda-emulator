# SPDX-License-Identifier: Apache-2.0
"""ld, st, atom and red of .shared::cluster from inline PTX, held to a GB10 (gb10.json; gpuq gate in README.md).

    check.py build CC LIBRARY OPT       the translator's forms against forms.py, spellings it must refuse, run.cu
                                        translated and run at both shifts = the GB10 and the model, each form
                                        seen by the shift control, two faults in the translator detected, stops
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

# ptxas 13.5 takes each of these for sm_121a; none is one of this test's forms, and each must stop by name: v8 of
# 8- and 16-bit types (outside the PTX ISA 9.5 grammar), .weak, .volatile, ordered and scoped forms,
# floating-point and 128-bit atom and red (the next families on the engine).
REFUSED = ('ld.shared::cluster.v8.u8', 'st.shared::cluster.v8.b16', 'ld.weak.shared::cluster.u32',
           'st.weak.shared::cluster.v2.f32', 'ld.volatile.shared::cluster.u32',
           'ld.relaxed.cluster.shared::cluster.u32',
           'st.release.cluster.shared::cluster.b64', 'ld.acquire.gpu.shared::cluster.v4.u32',
           'atom.cluster.shared::cluster.add.u32', 'red.gpu.shared::cluster.or.b32',
           'atom.acquire.cluster.shared::cluster.exch.b64', 'atom.shared::cluster.add.f32',
           'atom.shared::cluster.cas.b128', 'red.shared::cluster.add.noftz.f16x2', 'atom.shared::cluster.add.noftz.bf16')
# Operands the translator must refuse for a form it has: an immediate address, a 16-bit address register, a data
# register narrower than the type, a displacement past 32 bits.
BAD_OPERANDS = (('ld.shared::cluster.u32 %0, [64];', '"=r"(x)', ''),
                ('ld.shared::cluster.u32 %0, [%1];', '"=r"(x)', ' : "h"(s)'),
                ('ld.shared::cluster.u64 %0, [%1];', '"=r"(x)', ' : "r"(a)'),
                ('atom.shared::cluster.add.u64 %0, [%1], %2;', '"=l"(y)', ' : "r"(a), "r"(x)'),
                ('st.shared::cluster.u32 [%0+4294967296], %1;', '', ' : "r"(a), "r"(x)'))
# Wrong lowerings in a copy of the translator: every load zero-extended, and every displacement dropped.
FAULTS = ((", {str(signed).lower()}>({ptr})')", ", false>({ptr})')"),
          ("        return f'{ty}({ptr} + static_cast<{ty}>({delta}))'", "        return ptr"))


def need(condition, message):
    if not condition:
        sys.exit(f'FAIL {message}')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def statement(text, outs, ins):
    return f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile({json.dumps(text)} : {outs}{ins});'


def refusal(t, text, outs, ins):
    try:
        t['translate'](statement(text, outs, ins), True)
    except t['Refuse'] as error:
        return str(error)
    return None


def inventory(t):
    table = t['CLUSTER_SHARED']
    listed = forms.forms()
    need([op for op, _, _ in listed] == list(dict.fromkeys(op for op, _, _ in listed)), 'forms.py repeats a form')
    need(set(table) == {op for op, _, _ in listed}, sorted(set(table) ^ {op for op, _, _ in listed})[:5])
    for op, family, data in listed:
        row = table[op]
        if family in ('ld', 'st'):
            n, ty, w = data
            need(row[:6] == ('ldst', family == 'ld', n, ty, w, ty[0] == 's'), f'{op}: {row}')
        else:
            ty = data[1]
            need(row[0] == 'atom' and row[1] == (family == 'red') and row[3] == ('l' if ty.endswith('64') else 'r')
                 and row[4] == (ty[0] == 's'), f'{op}: {row}')
    for op in REFUSED:
        said = refusal(t, f'{op} %0, [%1];', '"=r"(x)', ' : "r"(a)')
        need(said and f'unsupported PTX {op}:' in said, f'{op} was not refused by name: {said}')
    for text, outs, ins in BAD_OPERANDS:
        need(refusal(t, text, outs, ins), f'{text} was taken')


def translate(tool, compiler, includes, library, opt, work, name):
    """run.cu translated by tool and linked with library: the path of the program."""
    forms_inc = work / 'forms.inc'
    raw, low, exe = work / f'{name}.ii', work / f'{name}.low.ii', work / name
    subprocess.run([compiler, '-x', 'c++', '-E', '-P', '-std=c++17', '-DCUDA_EMULATOR_TRANSLATE_PTX',
                    f'-DFORMS="{forms_inc}"', *[f'-I{i}' for i in includes], HERE / 'run.cu', '-o', raw],
                   check=True, timeout=300)
    t = runpy.run_path(str(tool))
    text, report = t['translate'](raw.read_text(), strict=True)
    need(not report['refused'], report['refused'])
    lowered = report['lowered']
    need(all(lowered.get(op, 0) >= 1 for op, _, _ in g.FORMS), 'a form was not lowered')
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
    """The bytes of form j in an output of run.cu: its records (ld, atom) or its slots in each block (st, red)."""
    _, family, _ = g.FORMS[j]
    if family in ('ld', 'atom'):
        rec = lambda b, t: ((b * g.THREADS + t) * g.COUNT + j) * g.RECORD
        return b''.join(data[rec(b, t):rec(b, t) + g.RECORD] for b in range(g.BLOCKS) for t in range(g.THREADS))
    base = g.BLOCKS * g.THREADS * g.COUNT * g.RECORD
    width = 16 if family == 'st' else 8
    return b''.join(data[base + b * g.SMEM + oracle.offset(j, t):][:width] for b in range(g.BLOCKS)
                    for t in range(g.THREADS))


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
    with tempfile.TemporaryDirectory(prefix='cluster-shared-') as path:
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
            if done.returncode != 0:  # the engine stops at an access the fault moved: detected
                need(done.returncode == -signal.SIGABRT and 'shared::cluster' in done.stderr, done.stderr[-300:])
                caught.append('a stop')
                continue
            bad = (work / 'bad.bin').read_bytes()
            changed = [g.FORMS[j][0] for j in range(g.COUNT) if form_bytes(bad, j) != form_bytes(normal, j)]
            need(changed and sha(bad) != gold['shift0'], f'fault {number} was not detected')
            caught.append(f'{len(changed)} forms')
        for case in ('misaligned', 'outside'):
            done = subprocess.run([exe, work / 'stop.bin', '0', case], capture_output=True, text=True, timeout=120)
            need(done.returncode == -signal.SIGABRT and 'ld.shared::cluster' in done.stderr,
                 f'{case}: {done.returncode} {done.stderr[-300:]}')
    print(f'{g.COUNT} forms of .shared::cluster ({len(normal):,} bytes per run) equal to the GB10 and to the model at '
          f'both shifts; the shift changes the bytes of every form; {len(REFUSED)} spellings and '
          f'{len(BAD_OPERANDS)} operand shapes refused; zero extension detected in {caught[0]}, a dropped '
          f'displacement in {caught[1]}; 2 stops by name')


def installed_mode(build, config, compiler):
    gold = json.loads((HERE / 'gb10.json').read_text())
    with tempfile.TemporaryDirectory(prefix='cluster-shared-installed-') as path:
        work = Path(path)
        stage, package = work / 'stage', work / 'relocated package'
        subprocess.run(['cmake', '--install', build, '--config', config or 'Release', '--prefix', stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob('lib*/libcuda_emulator_sim.a'))
        headers = list(package.rglob('ptx_inline.h'))
        need(len(archives) == len(headers) == 1, 'the install has one library and one ptx_inline.h')
        include = headers[0].parent
        need((include / 'ptx_dsmem.h').is_file(), 'the install has no ptx_dsmem.h')
        sources(gold, work)
        exe = translate(ROOT / 'tools' / 'inline_ptx.py', compiler, [include, include / 'include'], archives[0], '2',
                        work, 'run')
        gb10_check(gold, output(exe, work, '0'), output(exe, work, '1'), 'installed')
    print(f'{g.COUNT} forms of .shared::cluster from the relocated install equal to the GB10 and to the model at both '
          f'shifts')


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
