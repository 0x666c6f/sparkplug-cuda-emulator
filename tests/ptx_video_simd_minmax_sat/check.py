# SPDX-License-Identifier: Apache-2.0
"""Replay SIMD video minimum, maximum and average with .sat (vmin2, vmax2, vavrg2, vmin4, vmax4, vavrg4) through tools/inline_ptx.py against GB10 job 2783."""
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
ROWS = 65536
# Wrong source, never a wrong expectation. Counts are of the 786,432 output words.
# One wrong source per form, never a wrong expectation. Counts are of the 786,432 output words.
MUTANTS = {
    'vmin2.u32.u32.u32.sat as vmax2.u32.u32.u32.sat': ('"vmin2.u32.u32.u32.sat ', '"vmax2.u32.u32.u32.sat '),
    'vmin2.s32.s32.s32.sat as vmin2.u32.u32.u32.sat': ('"vmin2.s32.s32.s32.sat ', '"vmin2.u32.u32.u32.sat '),
    'vmax2.u32.u32.u32.sat as vmin2.u32.u32.u32.sat': ('"vmax2.u32.u32.u32.sat ', '"vmin2.u32.u32.u32.sat '),
    'vmax2.s32.s32.s32.sat as vmax2.u32.u32.u32.sat': ('"vmax2.s32.s32.s32.sat ', '"vmax2.u32.u32.u32.sat '),
    'vmin4.u32.u32.u32.sat as vmax4.u32.u32.u32.sat': ('"vmin4.u32.u32.u32.sat ', '"vmax4.u32.u32.u32.sat '),
    'vmin4.s32.s32.s32.sat as vmin4.u32.u32.u32.sat': ('"vmin4.s32.s32.s32.sat ', '"vmin4.u32.u32.u32.sat '),
    'vmax4.u32.u32.u32.sat as vmin4.u32.u32.u32.sat': ('"vmax4.u32.u32.u32.sat ', '"vmin4.u32.u32.u32.sat '),
    'vmax4.s32.s32.s32.sat as vmax4.u32.u32.u32.sat': ('"vmax4.s32.s32.s32.sat ', '"vmax4.u32.u32.u32.sat '),
    'vavrg2.u32.u32.u32.sat as vmax2.u32.u32.u32.sat': ('"vavrg2.u32.u32.u32.sat ', '"vmax2.u32.u32.u32.sat '),
    'vavrg2.s32.s32.s32.sat as vavrg2.u32.u32.u32.sat': ('"vavrg2.s32.s32.s32.sat ', '"vavrg2.u32.u32.u32.sat '),
    'vavrg4.u32.u32.u32.sat as vmin4.u32.u32.u32.sat': ('"vavrg4.u32.u32.u32.sat ', '"vmin4.u32.u32.u32.sat '),
    'vavrg4.s32.s32.s32.sat as vavrg4.u32.u32.u32.sat': ('"vavrg4.s32.s32.s32.sat ', '"vavrg4.u32.u32.u32.sat '),
}
RULES = {'unsigned': 342177, 'truncated-average': 183526, 'half-up': 73733}
# Spellings ptxas sm_121a rejects stay refused.
INVALID = {
    'vmin2.sat on u16': ('"vmin2.u32.u32.u32.sat ', '"vmin2.u16.u16.u16.sat '),
    'vavrg4 with .clamp': ('"vavrg4.s32.s32.s32.sat ', '"vavrg4.s32.s32.s32.clamp '),
}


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
        source = work / 'video_simd_minmax_sat.cu'
        run(work, sys.executable, '-IB', HERE / 'generate.py', source, HERE / 'template.cu', capture_output=True)
        text = source.read_text()
        need(hashlib.sha256(text.encode()).hexdigest() == GOLD['source']['video_simd_minmax_sat.cu'], 'generated source differs from the captured one')
        words, report = build(work, flags, library, 'video', text)
        forms = dict.fromkeys(cases, 1)
        need(report == {'lowered': forms, 'refused': {}}, report)
        need(hashlib.sha256(words.tobytes()).hexdigest() == GOLD['sha256']['video_simd_minmax_sat.out'], 'emulator differs from the GB10 words')
        inputs, outputs = words[:3 * ROWS], words[3 * ROWS:]
        need(outputs == oracle.expected(inputs), 'GB10 words differ from the exact integer rule')
        for rule, count in RULES.items():
            wrong = sum(a != b for a, b in zip(outputs, oracle.expected(inputs, rule)))
            need(wrong == count, f'rule {rule}: {wrong} words differ, expected {count}')
        changed = {}
        for name, (old, new) in MUTANTS.items():
            need(text.count(old) == 1, 'cannot locate ' + old)
            mutant, _ = build(work, flags, library, 'mutant', text.replace(old, new))
            changed[name] = sum(a != b for a, b in zip(words, mutant))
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
