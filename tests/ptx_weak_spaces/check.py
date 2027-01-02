# SPDX-License-Identifier: Apache-2.0
"""Loads and stores with an explicit .weak outside global and parameter memory: ptxas's rule, the translator over
every candidate, and the GB10's bytes for .weak and for the same accesses spelled without it."""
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

# Spellings that ptxas 13.5 refuses for sm_121a, that it takes outside the PTX ISA grammar, whose memory belongs to
# another lane (shared::cluster), or that a GB10 stops at a shared or local address (generic 256-bit): each must stop
# by name.
REFUSED = ('st.weak.const.u32', 'ld.weak.shared.v4.b64', 'st.weak.local.v8.f32', 'ld.weak.v2.b128', 'ld.weak.v8.f64',
           'st.weak.shared.v8.u8', 'st.weak.v8.b16', 'st.weak.local.v8.s16', 'ld.weak.shared::cluster.u32',
           'st.weak.shared::cluster.v2.f32', 'ld.weak.v8.b32', 'ld.weak.v4.s64', 'st.weak.v8.f32', 'st.weak.v4.u64')
# A wrong lowering in a copy of the translator: an explicit .weak signed load read as unsigned. It must not match the
# GB10.
FAULT = ('    return m[1] + m[2]\n', "    return m[1] + re.sub(r'\\.s(8|16|32|64)$', r'.u\\1', m[2])\n")


def need(condition, message):
    if not condition:
        sys.exit(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def statement(op):
    """One asm statement of op with registers of its own type."""
    n = generate.shape(op)[0]
    k = generate.kind(op, 0)
    place = '{' + ','.join(f'%{i}' for i in range(n)) + '}' if n > 1 else '%0'
    if op.startswith('ld'):
        text = f'{op} {place}, [%{n}];'
        ops = ', '.join(f'"={k}"(v{i})' for i in range(n)) + ' : "l"(p)'
    else:
        values = '{' + ','.join(f'%{i + 1}' for i in range(n)) + '}' if n > 1 else '%1'
        text = f'{op} [%0], {values};'
        ops = ' : "l"(p), ' + ', '.join(f'"{k}"(v{i})' for i in range(n))
    return f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile({json.dumps(text)} : {ops});'


def takes(t, op):
    try:
        t['translate'](statement(op), True)
        return True
    except t['Refuse']:
        return False


def matrix(tool):
    t = runpy.run_path(str(tool))
    candidates = list(forms.candidates())
    accepted = {op for op in candidates if forms.accepted(op)}
    taken = {op for op in candidates if takes(t, op)}
    scope = set(forms.scope())
    need(forms.digest(accepted) == forms.DIGEST, 'the rule no longer gives ptxas 13.5\'s accepted spellings')
    need(not taken - accepted, sorted(taken - accepted)[:5])
    need(scope == taken, sorted(scope ^ taken)[:5])
    need(all(takes(t, forms.plain(op)) for op in scope), 'a plain twin is not lowered')
    for op in REFUSED:
        try:
            t['translate'](statement(op), True)
            sys.exit(f'{op} was taken')
        except t['Refuse'] as error:
            need(f'unsupported PTX {op}:' in str(error), str(error))
    return len(candidates), len(accepted), len(taken)


def build(work, flags, library, source, tool):
    raw, translated, binary = work / 'raw.ii', work / 'translated.ii', work / 'run'
    shutil.copy(HERE / 'common.h', work)
    shutil.copy(HERE / 'run.cu', work)
    subprocess.run([*flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', f'-DWEAK="{source.name}"',
                    work / 'run.cu', '-o', raw], cwd=work, check=True, timeout=300)
    subprocess.run([sys.executable, '-IB', tool, raw, '-o', translated, '--strict'], cwd=work, check=True, timeout=300)
    subprocess.run([*flags, translated, library, '-o', binary], cwd=work, check=True, timeout=900)
    (work / 'weak.bin').unlink(missing_ok=True)
    subprocess.run([binary], cwd=work, check=True, timeout=300)
    return (work / 'weak.bin').read_bytes()


def main():
    gold = json.loads((HERE / 'gb10.json').read_text())
    cc, library, opt = sys.argv[1:]
    library = str(Path(library).resolve())
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    tool = ROOT / 'tools' / 'inline_ptx.py'
    candidates, accepted, taken = matrix(tool)
    spellings = forms.scope()
    size = generate.RECORD
    with tempfile.TemporaryDirectory(prefix='weak-spaces-') as path:
        work = Path(path)
        for name, extra in (('weak.cu', []), ('plain.cu', ['plain']), ('mutant.cu', ['mutant'])):
            subprocess.run([sys.executable, '-IB', HERE / 'generate.py', work / name, *extra], check=True, timeout=120)
            need(sha((work / name).read_bytes()) == gold['sources'][name], f'{name} differs from the GB10 source')
        for name in ('common.h', 'run.cu'):
            need(sha((HERE / name).read_bytes()) == gold['sources'][name], f'{name} differs from the GB10 source')
        need(gold['plain'] == gold['normal'], 'on the GB10 the plain spellings differ from .weak')
        normal = build(work, flags, library, work / 'weak.cu', tool)
        need(normal == oracle.records(spellings), 'a record differs from the independent model')
        need(sha(normal) == gold['normal'], 'records differ from the GB10')
        need(build(work, flags, library, work / 'plain.cu', tool) == normal, 'the plain spellings differ from .weak')
        mutant = build(work, flags, library, work / 'mutant.cu', tool)
        need(sha(mutant) == gold['mutant'], 'mutant records differ from the GB10')
        changed = [j for j in range(len(spellings)) if normal[size * j:size * (j + 1)] != mutant[size * j:size * (j + 1)]]
        need(changed == [generate.mutant_index(spellings)], changed)
        faulty = work / 'inline_ptx_fault.py'
        source = tool.read_text()
        need(source.count(FAULT[0]) == 1, 'fault anchor')
        faulty.write_text(source.replace(FAULT[0], FAULT[1]))
        wrong = build(work, flags, library, work / 'weak.cu', faulty)
        shown = sum(normal[size * j:size * (j + 1)] != wrong[size * j:size * (j + 1)] for j in range(len(spellings)))
        need(shown and sha(wrong) != gold['normal'], 'the signed-as-unsigned fault was not detected')
    print(f'{accepted} of {candidates} candidate spellings are ptxas 13.5\'s; the translator takes {taken}, none that '
          f'ptxas refuses. All {len(spellings)}: {len(normal)} bytes equal to the GB10, to the model and to the plain '
          f'spellings. Mutant: record {changed[0]} only. {len(REFUSED)} spellings refused by name; a signed-as-unsigned '
          f'fault changes {shown} records.')


if __name__ == '__main__':
    main()
