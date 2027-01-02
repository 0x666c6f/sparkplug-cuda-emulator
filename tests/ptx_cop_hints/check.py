# SPDX-License-Identifier: Apache-2.0
"""Hinted global loads and stores with a cache operator or .nc: ptxas's rule, the translator over every candidate,
and the GB10's bytes."""
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import forms  # noqa: E402
import generate  # noqa: E402
import oracle  # noqa: E402

# Spellings that ptxas 13.5 refuses for sm_121a, and in-scope look-alikes: each must stop by name.
REFUSED = ('ld.global.cg.L1::evict_last.u32', 'ld.global.lu.nc.L2::cache_hint.u32', 'st.global.wb.L2::128B.u32',
           'ld.global.nc.L2::evict_last.u32', 'st.global.ca.L2::cache_hint.u32', 'ld.global.wt.L2::cache_hint.u32',
           'ld.global.ca.L2::cache_hint.v8.b32', 'ld.global.nc.L2::256B.v8.f32', 'ld.global.nc.L1::evict_bogus.u32')
# A wrong lowering in a copy of the translator: a signed element read as unsigned. It must not match the GB10.
FAULT = ("    return f'{m[1]}.global{cop}{nc}.{field}'", "    return f'{m[1]}.global{cop}{nc}.{field.replace(\"s\", \"u\")}'")


def need(condition, message):
    if not condition:
        sys.exit(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def statement(op):
    """One asm statement of op with registers of its own type, as hints.cu uses."""
    n = generate.shape(op)[0]
    k = generate.kind(op)
    hint = '.L2::cache_hint' in op
    place = '{' + ','.join(f'%{i}' for i in range(n)) + '}' if n > 1 else '%0'
    if op.startswith('ld'):
        text = f'{op} {place}, [%{n}]' + (f', %{n + 1}' if hint else '') + ';'
        ops = ', '.join(f'"={k}"(v{i})' for i in range(n)) + ' : "l"(p)' + (', "l"(q)' if hint else '')
    else:
        values = '{' + ','.join(f'%{i + 1}' for i in range(n)) + '}' if n > 1 else '%1'
        text = f'{op} [%0], {values}' + (f', %{n + 1}' if hint else '') + ';'
        ops = ' : "l"(p), ' + ', '.join(f'"{k}"(v{i})' for i in range(n)) + (', "l"(q)' if hint else '')
    return f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile({json.dumps(text)} : {ops});'


def matrix(tool):
    t = runpy.run_path(str(tool))
    taken, accepted, scope = set(), set(), set(forms.scope())
    for op in forms.candidates():
        accepted.add(op) if forms.accepted(op) else None
        try:
            t['translate'](statement(op), True)
            taken.add(op)
        except t['Refuse']:
            pass
    need(forms.digest(accepted) == forms.DIGEST, 'the rule no longer gives ptxas 13.5\'s accepted spellings')
    need(not taken - accepted, sorted(taken - accepted)[:5])
    need(scope <= taken, sorted(scope - taken)[:5])
    for op in REFUSED:
        try:
            t['translate'](statement(op), True)
            sys.exit(f'{op} was taken')
        except t['Refuse'] as error:
            need(f'unsupported PTX {op}:' in str(error), str(error))
    return len(accepted), len(scope), len(taken)


def build(work, flags, library, source, tool):
    raw, translated, binary = work / 'raw.ii', work / 'translated.ii', work / 'run'
    shutil.copy(HERE / 'common.h', work)
    shutil.copy(HERE / 'run.cu', work)
    subprocess.run([*flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', f'-DHINTS="{source.name}"',
                    work / 'run.cu', '-o', raw], cwd=work, check=True, timeout=300)
    subprocess.run([sys.executable, '-IB', tool, raw, '-o', translated, '--strict'], cwd=work, check=True, timeout=300)
    subprocess.run([*flags, translated, library, '-o', binary], cwd=work, check=True, timeout=900)
    (work / 'hints.bin').unlink(missing_ok=True)
    subprocess.run([binary], cwd=work, check=True, timeout=300)
    return (work / 'hints.bin').read_bytes()


def main():
    gold = json.loads((HERE / 'gb10.json').read_text())
    cc, library, opt = sys.argv[1:]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    tool = ROOT / 'tools' / 'inline_ptx.py'
    accepted, scope, taken = matrix(tool)
    spellings = forms.scope()
    with tempfile.TemporaryDirectory(prefix='cop-hints-') as path:
        work = Path(path)
        for name, extra in (('hints.cu', []), ('mutant.cu', ['mutant'])):
            subprocess.run([sys.executable, '-IB', HERE / 'generate.py', work / name, *extra], check=True, timeout=120)
            need(sha((work / name).read_bytes()) == gold['sources'][name], f'{name} differs from the GB10 source')
        for name in ('common.h', 'run.cu'):
            need(sha((HERE / name).read_bytes()) == gold['sources'][name], f'{name} differs from the GB10 source')
        normal = build(work, flags, library, work / 'hints.cu', tool)
        need(normal == oracle.records(spellings), 'a record differs from the independent model')
        need(sha(normal) == gold['normal'], 'records differ from the GB10')
        mutant = build(work, flags, library, work / 'mutant.cu', tool)
        need(sha(mutant) == gold['mutant'], 'mutant records differ from the GB10')
        changed = [j for j in range(len(spellings)) if normal[32 * j:32 * j + 32] != mutant[32 * j:32 * j + 32]]
        need(len(changed) == 1, changed)
        faulty = work / 'inline_ptx_fault.py'
        source = tool.read_text()
        need(source.count(FAULT[0]) == 1, 'fault anchor')
        faulty.write_text(source.replace(FAULT[0], FAULT[1]))
        wrong = build(work, flags, library, work / 'hints.cu', faulty)
        shown = sum(normal[32 * j:32 * j + 32] != wrong[32 * j:32 * j + 32] for j in range(len(spellings)))
        need(shown and sha(wrong) != gold['normal'], 'the signed-as-unsigned fault was not detected')
    print(f'{accepted} of {sum(1 for _ in forms.candidates())} candidate spellings are ptxas 13.5\'s; the translator takes '
          f'{taken}, none that ptxas refuses. All {scope} in scope: {len(normal)} bytes equal to the GB10 and to the '
          f'model. Mutant: record {changed[0]} only. {len(REFUSED)} spellings refused by name; a signed-as-unsigned '
          f'fault changes {shown} records.')


if __name__ == '__main__':
    main()
