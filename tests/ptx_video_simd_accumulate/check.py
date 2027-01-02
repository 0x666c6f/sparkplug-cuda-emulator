# SPDX-License-Identifier: Apache-2.0
"""Replay SIMD video instructions with .add (vadd, vsub, vavrg, vabsdiff, vmin, vmax on two and four lanes) through
tools/inline_ptx.py against GB10 jobs 3573 and 3574 (gb10.json)."""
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
# Wrong sources, never a wrong expectation: four lane-signedness controls, two lane-width controls and four operation
# controls. Counts are of the 16,384 rows.
MUTANTS = {
    'vadd2.s32.s32.s32.add as vadd2.s32.u32.u32.add': ('"vadd2.s32.s32.s32.add ', '"vadd2.s32.u32.u32.add '),
    'vmin4.u32.s32.u32.add as vmin4.u32.u32.u32.add': ('"vmin4.u32.s32.u32.add ', '"vmin4.u32.u32.u32.add '),
    'vmax2.s32.u32.s32.add as vmax2.s32.u32.u32.add': ('"vmax2.s32.u32.s32.add ', '"vmax2.s32.u32.u32.add '),
    'vsub4.u32.u32.u32.add as vsub2.u32.u32.u32.add': ('"vsub4.u32.u32.u32.add ', '"vsub2.u32.u32.u32.add '),
    'vabsdiff2.s32.s32.s32.add as vabsdiff4.s32.s32.s32.add': ('"vabsdiff2.s32.s32.s32.add ', '"vabsdiff4.s32.s32.s32.add '),
    'vavrg4.s32.s32.s32.add as vadd4.s32.s32.s32.add': ('"vavrg4.s32.s32.s32.add ', '"vadd4.s32.s32.s32.add '),
    'vadd2.u32.u32.u32.add as vsub2.u32.u32.u32.add': ('"vadd2.u32.u32.u32.add ', '"vsub2.u32.u32.u32.add '),
    'vmin2.s32.s32.s32.add as vmax2.s32.s32.s32.add': ('"vmin2.s32.s32.s32.add ', '"vmax2.s32.s32.s32.add '),
    'vabsdiff4.u32.u32.u32.add as vsub4.u32.u32.u32.add': ('"vabsdiff4.u32.u32.u32.add ', '"vsub4.u32.u32.u32.add '),
    'vavrg2.u32.s32.s32.add as vavrg2.u32.u32.u32.add': ('"vavrg2.u32.s32.s32.add ', '"vavrg2.u32.u32.u32.add '),
}
RULES = {'avrg-half-up': 52802, 'lane-wrap-d': 735495, 'a-unsigned': 591676, 'b-unsigned': 590090}
# Spellings ptxas rejects.
INVALID = {'vadd2 with .min': ('"vadd2.u32.u32.u32.add ', '"vadd2.u32.u32.u32.min '),
           'vavrg4 with .sat and .add': ('"vavrg4.s32.s32.s32.add ', '"vavrg4.s32.s32.s32.sat.add '),
           'vmax2 on u16': ('"vmax2.s32.s32.s32.add ', '"vmax2.u16.u16.u16.add ')}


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
        source = work / 'video_simd_accumulate.cu'
        run(work, sys.executable, '-IB', HERE / 'generate.py', source, HERE / 'template.cu', capture_output=True)
        text = source.read_text()
        need(hashlib.sha256(text.encode()).hexdigest() == GOLD['source']['video_simd_accumulate.cu'], 'generated source differs from the captured one')
        words, report = build(work, flags, library, 'video', text)
        forms = dict.fromkeys(cases, 1)
        need(report == {'lowered': forms, 'refused': {}}, report)
        need(hashlib.sha256(words.tobytes()).hexdigest() == GOLD['sha256']['video_simd_accumulate.out'], 'emulator differs from the GB10 words')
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
