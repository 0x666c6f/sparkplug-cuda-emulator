# SPDX-License-Identifier: Apache-2.0
"""Global loads with a cache operator or .nc and stores with a cache operator: ptxas's rule, the translator over
every candidate, and the GB10's bytes."""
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
REFUSED = ('ld.global.lu.nc.u32', 'ld.global.cv.nc.v2.f32', 'ld.global.ca.v8.u16', 'ld.global.cg.v8.b64',
           'st.global.ca.u32', 'ld.global.wb.u32', 'st.global.nc.u32', 'ld.global.cs.nc.v4.b128') + forms.NC_LEFT
# A wrong lowering in a copy of the translator: a signed element read as unsigned. It must not match the GB10.
FAULT = ("            sign = 'true' if field.startswith('s') else 'false'", "            sign = 'false'")


def need(condition, message):
    if not condition:
        sys.exit(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def statement(op):
    """One asm statement of op with registers of its own type, as hints.cu uses."""
    n = generate.shape(op)[0]
    k = generate.kind(op, 0)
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
    with tempfile.TemporaryDirectory(prefix='cop-types-') as path:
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
        R = generate.RECORD
        lanes = [generate.shape(s)[0] for s in spellings]
        need(all(8 * (n - 1) + 8 <= R for n in lanes), 'a register does not fit in its record')
        # Control of the record size: without lanes 4-7 of the v8 loads the model differs from the GB10 in exactly
        # those records, so every register of every spelling is compared.
        wide = [j for j, s in enumerate(spellings) if s.startswith('ld.') and lanes[j] == 8]
        cut = bytearray(normal)
        for j in wide:
            cut[R * j + 32:R * j + R] = b'\xa5' * (R - 32)
        need(wide and [j for j in range(len(spellings)) if cut[R * j:R * j + R] != normal[R * j:R * j + R]] == wide,
             'lanes 4-7 of the v8 loads are not in their own records')
        changed = [j for j in range(len(spellings)) if normal[R * j:R * j + R] != mutant[R * j:R * j + R]]
        need(len(changed) == 1, changed)
        faulty = work / 'inline_ptx_fault.py'
        source = tool.read_text()
        need(source.count(FAULT[0]) == 1, 'fault anchor')
        faulty.write_text(source.replace(FAULT[0], FAULT[1]))
        wrong = build(work, flags, library, work / 'hints.cu', faulty)
        shown = sum(normal[R * j:R * j + R] != wrong[R * j:R * j + R] for j in range(len(spellings)))
        need(shown and sha(wrong) != gold['normal'], 'the signed-as-unsigned fault was not detected')
    print(f'{accepted} of {sum(1 for _ in forms.candidates())} candidate spellings are ptxas 13.5\'s; the translator takes '
          f'{taken}, none that ptxas refuses. All {scope} in scope: {len(normal)} bytes equal to the GB10 and to the '
          f'model, {R} bytes per record (all {len(wide)} v8 loads whole). Mutant: record {changed[0]} only. {len(REFUSED)} spellings refused by name; a signed-as-unsigned '
          f'fault changes {shown} records.')


if __name__ == '__main__':
    main()
