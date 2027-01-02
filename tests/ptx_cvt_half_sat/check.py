# SPDX-License-Identifier: Apache-2.0
"""Replay FP32-to-FP16 cvt with .sat, .ftz.sat and their plain forms through tools/inline_ptx.py against GB10 gate 2348."""
import array
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLD = json.loads((HERE / 'gb10.json').read_text())
FORMS = [f'cvt.{m}{f}{s}.f16.f32' for m in ('rn', 'rz', 'rm', 'rp') for f in ('', '.ftz') for s in ('', '.sat')]
ROWS = 65536 * 4 + 9 * 2 * 512
# Wrong source, never a wrong expectation. Counts are of the 16-bit output words.
MUTANTS = {
    'rn.sat as rz.sat': ('"cvt.rn.sat.f16.f32 ', '"cvt.rz.sat.f16.f32 '),
    'sat dropped from rp.ftz': ('"cvt.rp.ftz.sat.f16.f32 ', '"cvt.rp.ftz.f16.f32 '),
}
REFUSED = ('cvt.rn.sat.bf16.f32', 'cvt.rni.sat.f16.f32')


def clamp(v, rule=''):
    """The .sat word from the plain FP16 word."""
    if rule == 'negative-zero-kept' and v == 0x8000:
        return v
    if rule == 'nan-kept' and v > 0x7c00 and v & 0x7fff > 0x7c00:
        return v
    return 0 if v > 0x7c00 else 0x3c00 if v >= 0x3c00 else v


def satisfied(words, rule=''):
    """Words where a .sat column is not the clamp of its plain column."""
    return sum(words[i + 1] != clamp(words[i], rule) for i in range(0, len(words), 2))


def need(ok, message):
    if not ok:
        sys.exit(message)


def run(work, *command, **kw):
    return subprocess.run(command, cwd=work, check=True, timeout=240, **kw)


def build(work, flags, library, name, text):
    source, raw, translated, report = (work / (name + s) for s in ('.cu', '.raw.ii', '.ii', '.json'))
    source.write_text(text)
    run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', source, '-o', raw)
    command = [sys.executable, '-IB', ROOT / 'tools' / 'inline_ptx.py', raw, '-o', translated, '--report', report, '--strict']
    run(work, *command)
    exe = work / name
    run(work, *flags, translated, library, '-o', exe)
    out = work / (name + '.bin')
    run(work, exe, out)
    data = out.read_bytes()
    words = array.array('H')
    words.frombytes(data[4 * ROWS:])
    return data, words, json.loads(report.read_text()), raw, command


def main():
    cc, library, opt = sys.argv[1:]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    text = (HERE / 'half_sat.cu').read_text()
    need(hashlib.sha256(text.encode()).hexdigest() == GOLD['source']['half_sat.cu'], 'half_sat.cu differs from the captured source')
    with tempfile.TemporaryDirectory() as path:
        work = Path(path)
        data, words, report, raw, command = build(work, flags, library, 'half', text)
        need(report == {'lowered': dict.fromkeys(FORMS, 1), 'refused': {}}, report)
        need(len(words) == 16 * ROWS and hashlib.sha256(data).hexdigest() == GOLD['sha256']['half_sat.out'], 'emulator differs from the GB10 words')
        need(satisfied(words) == 0, '.sat is not the clamp of the plain result')
        for rule, count in GOLD['rules'].items():
            wrong = satisfied(words, rule)
            need(wrong == count, f'rule {rule}: {wrong} words differ, expected {count}')
        changed = {}
        for name, (old, new) in MUTANTS.items():
            need(text.count(old) == 1, 'cannot locate ' + old)
            _, mutant, _, _, _ = build(work, flags, library, 'mutant', text.replace(old, new))
            changed[name] = sum(a != b for a, b in zip(words, mutant))
        print(json.dumps(changed))
        need(all(changed.values()) and changed == GOLD['mutants'], f'mutants {changed}, expected {GOLD["mutants"]}')
        original = raw.read_text()
        anchor = 'cvt.rz.sat.f16.f32 %0'
        need(original.count(anchor) == 1, 'cannot introduce an unsupported variant')
        for invalid in REFUSED:
            raw.write_text(original.replace(anchor, invalid + ' %0', 1))
            refused = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=240)
            need(refused.returncode == 1 and f'unsupported PTX {invalid}' in refused.stderr, (invalid, refused.stderr[-300:]))
    print(f'{len(FORMS)} forms match GB10 on {ROWS:,} FP32 inputs; .sat is the clamp of the plain result; '
          f'{len(GOLD["rules"])} wrong rules and {len(MUTANTS)} wrong sources rejected; {len(REFUSED)} invalid forms refused')


if __name__ == '__main__':
    main()
