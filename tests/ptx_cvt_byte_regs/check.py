# SPDX-License-Identifier: Apache-2.0
"""Replay integer cvt with an 8-bit type on 16-, 32- and 64-bit registers through tools/inline_ptx.py against GB10 gate 2424."""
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
ROWS = 8192
# Wrong source, never a wrong expectation. Counts are of the 2,359,296 output words.
MUTANTS = {
    'u8 read as s8 into a 64-bit s16 register': ('"cvt.s16.u8 %0, %1;" : "=l"(o) : "h"', '"cvt.s16.s8 %0, %1;" : "=l"(o) : "h"'),
    'sat dropped from s64 to u8 in a 16-bit register': ('"cvt.sat.u8.s64 %0, %1;" : "=h"(o) : "l"', '"cvt.u8.s64 %0, %1;" : "=h"(o) : "l"'),
}
RULES = {'zero-extended': 314523, 'high-bits-kept': 781607}
# Registers narrower than the instruction type stay refused.
NARROW = {
    'cvt.s32.s8 into a 16-bit register': ('"cvt.s32.s8 %0, %1;" : "=r"(o) : "h"', '"cvt.s32.s8 %0, %1;" : "=h"(o) : "h"'),
    'cvt.u8.u64 from a 32-bit register': ('"cvt.u8.u64 %0, %1;" : "=h"(o) : "l"', '"cvt.u8.u64 %0, %1;" : "=h"(o) : "r"'),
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
    words = array.array('Q')
    words.frombytes(out.read_bytes())
    return words, json.loads(report.read_text())


def main():
    cc, library, opt = sys.argv[1:]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    cases = list(generate.cases())
    with tempfile.TemporaryDirectory() as path:
        work = Path(path)
        source = work / 'cvt_byte_regs.cu'
        run(work, sys.executable, '-IB', HERE / 'generate.py', source, HERE / 'template.cu', capture_output=True)
        text = source.read_text()
        need(hashlib.sha256(text.encode()).hexdigest() == GOLD['source']['cvt_byte_regs.cu'], 'generated source differs from the captured one')
        words, report = build(work, flags, library, 'regs', text)
        forms = {}
        for op, _, _ in cases:
            forms[op] = forms.get(op, 0) + 1
        need(report == {'lowered': forms, 'refused': {}}, report)
        need(hashlib.sha256(words.tobytes()).hexdigest() == GOLD['sha256']['cvt_byte_regs.out'], 'emulator differs from the GB10 words')
        inputs, outputs = words[:ROWS], words[ROWS:]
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
        for name, (old, new) in NARROW.items():
            need(text.count(old) == 1, 'cannot locate ' + old)
            done, _, _ = translate(work, flags, 'narrow', text.replace(old, new), capture_output=True, text=True)
            need(done.returncode == 1 and 'expected' in done.stderr, (name, done.stderr[-300:]))
    print(f'{len(forms)} forms in {len(cases)} register shapes match GB10 and the exact rule on {ROWS} inputs; '
          f'{len(RULES)} wrong rules and {len(MUTANTS)} wrong sources rejected; {len(NARROW)} narrow registers refused')


if __name__ == '__main__':
    main()
