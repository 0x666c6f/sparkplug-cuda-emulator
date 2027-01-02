# SPDX-License-Identifier: Apache-2.0
"""Hinted global loads and stores: ptxas's rule, the translator over every candidate, and the GB10's bytes."""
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
REFUSED = ('st.global.L2::128B.u32', 'ld.volatile.global.L1::evict_last.u32', 'ld.volatile.global.L2::cache_hint.u32',
           'ld.global.L2::evict_last.u32', 'st.global.L2::evict_first.v2.u64', 'ld.global.L1::evict_bogus.u32',
           'ld.release.gpu.global.L1::evict_last.u32', 'st.acquire.gpu.global.L1::evict_last.u32')
# A wrong lowering in a copy of the translator: a signed element read as unsigned. It must not match the GB10.
FAULT = ('    return f\'{m[1]}{"" if order == ".weak" else order}.global.{field}\'',
         '    return f\'{m[1]}{"" if order == ".weak" else order}.global.{field.replace("s", "u")}\'')


def need(condition, message):
    if not condition:
        sys.exit(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def statement(op):
    """One asm statement of op with registers of its own type, as the matrix used."""
    n, letter, width = generate.shape(op)
    k = {'f': {32: 'f', 64: 'd'}}.get(letter, {}).get(width) or {8: 'h', 16: 'h', 32: 'r', 64: 'l', 128: 'q'}[width]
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


def check_digest(data, expected):
    observed = sha(data)
    need(observed == expected, f'GB10 mismatch: expected={expected} observed={observed}')


def main():
    cc, library, opt, *selected = sys.argv[1:]
    parts = ('spellings', 'normal', 'mutant', 'translator_fault')
    if selected and (len(selected) != 1 or selected[0] not in parts):
        sys.exit('invalid global hints partition')
    parts = selected or parts
    tool = ROOT / 'tools' / 'inline_ptx.py'
    if 'spellings' in parts:
        accepted, scope, taken = matrix(tool)
        print(f'{accepted} of {sum(1 for _ in forms.candidates())} candidate spellings are ptxas 13.5\'s; '
              f'the translator takes {taken}, none that ptxas refuses; all {scope} in scope taken; '
              f'{len(REFUSED)} spellings refused by name.')
    if parts == ['spellings']:
        return

    gold = json.loads((HERE / 'gb10.json').read_text())
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    spellings = forms.scope()
    reference = oracle.records(spellings)
    for name in ('common.h', 'run.cu'):
        need(sha((HERE / name).read_bytes()) == gold['sources'][name], f'{name} differs from the GB10 source')

    def generated(work, name, *flags):
        subprocess.run([sys.executable, '-IB', HERE / 'generate.py', work / name, *flags], check=True, timeout=120)
        need(sha((work / name).read_bytes()) == gold['sources'][name], f'{name} differs from the GB10 source')
        return work / name

    def changed(data):
        need(len(data) == len(reference), 'wrong number of record bytes')
        return [i for i in range(len(spellings)) if reference[32 * i:32 * i + 32] != data[32 * i:32 * i + 32]]

    with tempfile.TemporaryDirectory(prefix='global-hints-') as path:
        work = Path(path)
        if 'normal' in parts or 'translator_fault' in parts:
            source = generated(work, 'hints.cu')
        if 'normal' in parts:
            normal = build(work, flags, library, source, tool)
            need(normal == reference, 'a record differs from the independent model')
            check_digest(normal, gold['normal'])
            print(f'All {len(spellings)} in scope: {len(normal)} bytes equal to the GB10 and to the model.')
        if 'mutant' in parts:
            mutant = build(work, flags, library, generated(work, 'mutant.cu', 'mutant'), tool)
            check_digest(mutant, gold['mutant'])
            differences = changed(mutant)
            need(len(differences) == 1, differences)
            print(f'Mutant: record {differences[0]} only.')
        if 'translator_fault' in parts:
            faulty = work / 'inline_ptx_fault.py'
            text = tool.read_text()
            need(text.count(FAULT[0]) == 1, 'fault anchor')
            faulty.write_text(text.replace(FAULT[0], FAULT[1]))
            wrong = build(work, flags, library, source, faulty)
            differences = changed(wrong)
            need(differences and sha(wrong) != sha(reference), 'the signed-as-unsigned fault was not detected')
            print(f'A signed-as-unsigned fault changes {len(differences)} records.')


if __name__ == '__main__':
    main()
