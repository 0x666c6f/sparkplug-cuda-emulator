# SPDX-License-Identifier: Apache-2.0
"""Replay cvt to FP16, FP32 and FP64 from 8- and 16-bit integers through tools/inline_ptx.py against GB10 gate 2342."""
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
# Wrong source, never a wrong expectation. Counts are of the 2,097,152 output words.
MUTANTS = {
    'u8 as s8 into FP32': ('"cvt.rz.f32.u8 ', '"cvt.rz.f32.s8 '),
    's8 read as s16 into FP64': ('"cvt.rm.f64.s8 ', '"cvt.rm.f64.s16 '),
}
RULES = {'signed-as-unsigned': 524288, 'high-bits-kept': 783360}
REFUSED = ('cvt.rni.f32.s8', 'cvt.rzi.f16.u8')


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
    run(work, exe, out, str(len(list(generate.forms()))))
    words = array.array('Q')
    words.frombytes(out.read_bytes())
    return words, json.loads(report.read_text()), raw, command


def main():
    cc, library, opt = sys.argv[1:]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    with tempfile.TemporaryDirectory() as path:
        work = Path(path)
        source = work / 'cvt_narrow.cu'
        run(work, sys.executable, '-IB', HERE / 'generate.py', source, HERE / 'template.cu', capture_output=True)
        text = source.read_text()
        need(hashlib.sha256(text.encode()).hexdigest() == GOLD['source']['cvt_narrow.cu'], 'generated source differs from the captured one')
        words, report, raw, command = build(work, flags, library, 'narrow', text)
        forms = [op for op, _ in generate.forms()]
        need(report == {'lowered': dict.fromkeys(forms, 1), 'refused': {}}, report)
        need(hashlib.sha256(words.tobytes()).hexdigest() == GOLD['sha256']['cvt_narrow.out'], 'emulator differs from the GB10 words')
        need(words == oracle.expected(), 'GB10 words differ from the exact integer rule')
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
        anchor = 'cvt.rp.f16.u8 %0'
        need(original.count(anchor) == 1, 'cannot introduce an unsupported variant')
        for invalid in REFUSED:
            raw.write_text(original.replace(anchor, invalid + ' %0', 1))
            refused = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=240)
            need(refused.returncode == 1 and f'unsupported PTX {invalid}' in refused.stderr, (invalid, refused.stderr[-300:]))
    print(f'{len(forms)} forms match GB10 and the exact rule on all 65,536 register words; '
          f'{len(RULES)} wrong rules and {len(MUTANTS)} wrong sources rejected; {len(REFUSED)} invalid forms refused')


if __name__ == '__main__':
    main()
