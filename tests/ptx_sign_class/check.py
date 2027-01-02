# SPDX-License-Identifier: Apache-2.0
"""Replay abs, neg, copysign and testp on FP32 and FP64 through tools/inline_ptx.py against GB10 gates 2301 and 2307."""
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
FORMS = ['abs.f32', 'abs.ftz.f32', 'neg.f32', 'neg.ftz.f32', 'copysign.f32', 'abs.f64', 'neg.f64', 'copysign.f64'] + [
    f'testp.{c}.{t}' for t in ('f32', 'f64') for c in ('finite', 'infinite', 'number', 'notanumber', 'normal', 'subnormal')]
# Wrong source, never a wrong expectation: each must change exactly this many of the 4,194,304 output words.
MUTANTS = {
    'copysign operands swapped': ('"f"(s), "f"(x)', '"f"(x), "f"(s)'),
    'neg.f64 as abs.f64': ('"neg.f64 %0, %1;"', '"abs.f64 %0, %1;"'),
    'testp.normal as testp.finite': ('TEST("normal", "f32"', 'TEST("finite", "f32"'),
}
# Rules a lowering could plausibly use instead. The comparator must reject each on the GB10 words.
RULES = {'ieee-sign': 4302, 'copysign-canonical': 1021, 'normal-excludes-zero': 2}
REFUSED = ('abs.ftz.f64', 'neg.ftz.f64', 'copysign.ftz.f32', 'testp.normal.f16')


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
    return out.read_bytes(), json.loads(report.read_text()), raw, command


def main():
    cc, library, opt = sys.argv[1:]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    text = (HERE / 'sign.cu').read_text()
    need(hashlib.sha256(text.encode()).hexdigest() == GOLD['source']['sign.cu'], 'sign.cu differs from the captured source')
    with tempfile.TemporaryDirectory() as path:
        work = Path(path)
        out, report, raw, command = build(work, flags, library, 'sign', text)
        need(report == {'lowered': {**dict.fromkeys(FORMS, 1), 'selp.u32': 12}, 'refused': {}}, report)
        need(hashlib.sha256(out).hexdigest() == GOLD['sha256']['sign.out'], 'emulator differs from the GB10 words')
        need(oracle.compare(out) == 0, 'GB10 words differ from the independent bit rules')
        for rule, count in RULES.items():
            wrong = oracle.compare(out, rule)
            need(wrong == count, f'rule {rule}: {wrong} words differ, expected {count}')
        changed = {}
        for name, (old, new) in MUTANTS.items():
            need(text.count(old) == 1, 'cannot locate ' + old)
            mutant, _, _, _ = build(work, flags, library, 'mutant', text.replace(old, new))
            changed[name] = oracle.compare(mutant)
        print(json.dumps(changed))
        need(all(changed.values()) and changed == GOLD['mutants'], f'mutants {changed}, expected {GOLD["mutants"]}')
        original = raw.read_text()
        need(original.count('abs.ftz.f32 %0') == 1, 'cannot introduce an unsupported variant')
        for invalid in REFUSED:
            raw.write_text(original.replace('abs.ftz.f32 %0', invalid + ' %0', 1))
            refused = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=240)
            need(refused.returncode == 1 and f'unsupported PTX {invalid}' in refused.stderr, (invalid, refused.stderr[-300:]))
    print(f'{len(FORMS)} forms match GB10 on {oracle.ROWS:,} rows and the independent bit rules; '
          f'{len(RULES)} wrong rules and {len(MUTANTS)} wrong sources rejected; {len(REFUSED)} invalid forms refused')


if __name__ == '__main__':
    main()
