# SPDX-License-Identifier: Apache-2.0
"""Replay scalar vset with every comparison and a secondary operation (.add, .min, .max) through tools/inline_ptx.py
against GB10 jobs 3435 and 3436 (gb10.json)."""
import array
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import generate  # noqa: E402
import oracle  # noqa: E402

GOLD = json.loads((HERE / 'gb10.json').read_text())
ROWS = 16384
# Wrong sources, never a wrong expectation: five compare-signedness controls (three on a or b, two on how c is read with
# .max), three predicate controls and three secondary-operation controls. Counts are of the 16,384 rows.
MUTANTS = {
    'vset.s32.s32.lt.add as vset.u32.u32.lt.add': ('"vset.s32.s32.lt.add ', '"vset.u32.u32.lt.add '),
    'vset.s32.u32.gt.add as vset.u32.u32.gt.add': ('"vset.s32.u32.gt.add ', '"vset.u32.u32.gt.add '),
    'vset.u32.s32.ge.add as vset.u32.u32.ge.add': ('"vset.u32.s32.ge.add ', '"vset.u32.u32.ge.add '),
    'vset.s32.s32.ge.max as vset.u32.s32.ge.max': ('"vset.s32.s32.ge.max ', '"vset.u32.s32.ge.max '),
    'vset.u32.s32.eq.max as vset.s32.s32.eq.max': ('"vset.u32.s32.eq.max ', '"vset.s32.s32.eq.max '),
    'vset.u32.u32.eq.add as vset.u32.u32.ne.add': ('"vset.u32.u32.eq.add ', '"vset.u32.u32.ne.add '),
    'vset.s32.s32.le.add as vset.s32.s32.lt.add': ('"vset.s32.s32.le.add ', '"vset.s32.s32.lt.add '),
    'vset.u32.u32.gt.min as vset.u32.u32.ge.min': ('"vset.u32.u32.gt.min ', '"vset.u32.u32.ge.min '),
    'vset.s32.s32.eq.add as vset.s32.s32.eq.max': ('"vset.s32.s32.eq.add ', '"vset.s32.s32.eq.max '),
    'vset.u32.u32.lt.min as vset.u32.u32.lt.max': ('"vset.u32.u32.lt.min ', '"vset.u32.u32.lt.max '),
    'vset.s32.u32.ne.min as vset.s32.u32.ne.add': ('"vset.s32.u32.ne.min ', '"vset.s32.u32.ne.add '),
}
RULES = {'a-unsigned': 98904, 'b-unsigned': 97944, 'c-unsigned': 198264, 'c-by-b': 198264}
# Spellings ptxas rejects.
INVALID = {'vset with .sat': ('"vset.u32.u32.eq.add ', '"vset.u32.u32.eq.sat.add '),
           'vset on u16': ('"vset.s32.s32.ne.min ', '"vset.u16.u16.ne.min ')}


def need(ok, message):
    if not ok:
        sys.exit(message)


def run(work, *command, **kw):
    return subprocess.run(command, cwd=work, check=True, timeout=240, **kw)


def translate(work, flags, name, code, **kw):
    source, raw, translated, report = (work / (name + s) for s in ('.cu', '.raw.ii', '.ii', '.json'))
    source.write_text(code)
    run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', source, '-o', raw)
    command = [sys.executable, '-IB', ROOT / 'tools' / 'inline_ptx.py', raw, '-o', translated, '--report', report, '--strict']
    return subprocess.run(command, cwd=work, timeout=240, **kw), translated, report


def build(work, flags, library, name, text):
    done, translated, report = translate(work, flags, name, text)
    need(done.returncode == 0, name + ': translation failed')
    exe = work / name
    run(work, *flags, translated, library, '-o', exe)
    out = work / (name + '.bin')
    run(work, exe, out)
    words = array.array('I')
    words.frombytes(out.read_bytes())
    return words, json.loads(report.read_text())


def main():
    cc, library, opt = sys.argv[1:]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    cases = list(generate.forms())
    with tempfile.TemporaryDirectory() as path:
        work = Path(path)
        source = work / 'video_scalar_set_secondary.cu'
        run(work, sys.executable, '-IB', HERE / 'generate.py', source, HERE / 'template.cu', capture_output=True)
        text = source.read_text()
        need(hashlib.sha256(text.encode()).hexdigest() == GOLD['source']['video_scalar_set_secondary.cu'], 'generated source differs from the captured one')
        words, report = build(work, flags, library, 'video', text)
        forms = dict.fromkeys(cases, 1)
        need(report == {'lowered': forms, 'refused': {}}, report)
        need(hashlib.sha256(words.tobytes()).hexdigest() == GOLD['sha256']['video_scalar_set_secondary.out'], 'emulator differs from the GB10 words')
        inputs, outputs = words[:3 * ROWS], words[3 * ROWS:]
        need(outputs == oracle.expected(inputs), 'GB10 words differ from the exact integer rule')
        for rule, count in RULES.items():
            wrong = sum(a != b for a, b in zip(outputs, oracle.expected(inputs, rule)))
            need(wrong == count, f'rule {rule}: {wrong} words differ, expected {count}')
        # Each wrong source changes one form (one column), so all of them go into one build and each column is counted.
        mutated = text
        for name, (old, new) in MUTANTS.items():
            need(mutated.count(old) == 1, 'cannot locate ' + old)
            mutated = mutated.replace(old, new)
        mutant, _ = build(work, flags, library, 'mutant', mutated)
        n = len(cases)
        need(len(mutant) == len(words), 'mutant output size')
        changed = {}
        for name in MUTANTS:
            j = cases.index(name.split(' as ')[0])
            changed[name] = sum(words[3 * ROWS + i * n + j] != mutant[3 * ROWS + i * n + j] for i in range(ROWS))
        untouched = set(range(n)) - {cases.index(name.split(' as ')[0]) for name in MUTANTS}
        need(all(words[3 * ROWS + i * n + j] == mutant[3 * ROWS + i * n + j] for i in range(ROWS) for j in untouched),
             'a wrong source changed another form')
        print(json.dumps(changed))
        need(all(changed.values()) and changed == GOLD['mutants'], f'mutants {changed}, expected {GOLD["mutants"]}')
        for name, (old, new) in INVALID.items():
            need(text.count(old) == 1, 'cannot locate ' + old)
            done, _, _ = translate(work, flags, 'invalid', text.replace(old, new), capture_output=True, text=True)
            need(done.returncode == 1 and 'unsupported PTX ' + new.strip('" ') in done.stderr, (name, done.stderr[-300:]))
    print(f'{len(forms)} forms match GB10 and the exact rules on {ROWS} rows; '
          f'{len(RULES)} wrong rules and {len(MUTANTS)} wrong sources rejected; {len(INVALID)} invalid spellings refused')


if __name__ == '__main__':
    main()
