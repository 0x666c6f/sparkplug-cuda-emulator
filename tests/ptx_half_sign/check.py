# SPDX-License-Identifier: Apache-2.0
"""Replay abs and neg on FP16 and BF16, scalar and paired, through tools/inline_ptx.py against GB10 gate 2347."""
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
import oracle  # noqa: E402

GOLD = json.loads((HERE / 'gb10.json').read_text())
FORMS = [f'{op}{ftz}.{t}{x}' for x in ('', 'x2') for op, t, ftz in (
    ('abs', 'f16', ''), ('abs', 'f16', '.ftz'), ('neg', 'f16', ''), ('neg', 'f16', '.ftz'), ('abs', 'bf16', ''), ('neg', 'bf16', ''))]
# Wrong source, never a wrong expectation. Counts are of the 786,432 output words.
MUTANTS = {
    'abs.ftz.f16 without ftz': ('ONE("abs.ftz.f16", 1)', 'ONE("abs.f16", 1)'),
    'neg.bf16x2 as neg.f16x2': ('TWO("neg.bf16x2", 11)', 'TWO("neg.f16x2", 11)'),
}
RULES = {'ieee-sign': 25809, 'no-flush': 12140}
REFUSED = ('abs.ftz.bf16', 'neg.ftz.bf16x2')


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
    words = array.array('I')
    words.frombytes(out.read_bytes())
    return words, json.loads(report.read_text()), raw, command


def main():
    cc, library, opt = sys.argv[1:]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    text = (HERE / 'half_sign.cu').read_text()
    need(hashlib.sha256(text.encode()).hexdigest() == GOLD['source']['half_sign.cu'], 'half_sign.cu differs from the captured source')
    with tempfile.TemporaryDirectory() as path:
        work = Path(path)
        words, report, raw, command = build(work, flags, library, 'half', text)
        need(report == {'lowered': dict.fromkeys(FORMS, 1), 'refused': {}}, report)
        need(hashlib.sha256(words.tobytes()).hexdigest() == GOLD['sha256']['half_sign.out'], 'emulator differs from the GB10 words')
        need(words == oracle.expected(), 'GB10 words differ from the bit rules')
        for rule, count in RULES.items():
            wrong = sum(a != b for a, b in zip(words, oracle.expected(rule)))
            need(wrong == count, f'rule {rule}: {wrong} words differ, expected {count}')
        changed = {}
        for name, (old, new) in MUTANTS.items():
            need(text.count(old) == 1, 'cannot locate ' + old)
            mutant, _, _, _ = build(work, flags, library, 'mutant', text.replace(old, new))
            changed[name] = sum(a != b for a, b in zip(words, mutant))
        print(json.dumps(changed))
        need(all(changed.values()) and changed == GOLD['mutants'], f'mutants {changed}, expected {GOLD["mutants"]}')
        original = raw.read_text()
        anchor = '"abs.bf16"'
        need(original.count(anchor) == 1, 'cannot introduce an unsupported variant')
        for invalid in REFUSED:
            raw.write_text(original.replace(anchor, f'"{invalid}"', 1))
            refused = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=240)
            need(refused.returncode == 1 and f'unsupported PTX {invalid}' in refused.stderr, (invalid, refused.stderr[-300:]))
    print(f'{len(FORMS)} forms match GB10 and the bit rules on all 65,536 words per lane; '
          f'{len(RULES)} wrong rules and {len(MUTANTS)} wrong sources rejected; {len(REFUSED)} invalid forms refused')


if __name__ == '__main__':
    main()
