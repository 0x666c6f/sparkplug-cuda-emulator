# SPDX-License-Identifier: Apache-2.0
"""Replay the 80 float-to-integer cvt forms with .sat through tools/inline_ptx.py against GB10 gate 2337."""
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
SHAPES = (('f32', 64, 276480), ('f64', 32, 276480), ('f16', 64, 65536))
# Wrong source, never a wrong expectation. Counts are of 64-bit output words.
MUTANTS = {
    'rni as rzi for s8.f32': ('"cvt.rni.sat.s8.f32 ', '"cvt.rzi.sat.s8.f32 '),
    'u16 as s16 from f64': ('"cvt.rzi.sat.u16.f64 ', '"cvt.rzi.sat.s16.f64 '),
    'ftz dropped from rpi u8.f32': ('"cvt.rpi.ftz.sat.u8.f32 ', '"cvt.rpi.sat.u8.f32 '),
}
REFUSED = ('cvt.rni.ftz.sat.s8.f64', 'cvt.rni.ftz.sat.s8.f16', 'cvt.rni.sat.s8.s16')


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
    words = array.array('Q')
    words.frombytes(out.read_bytes())
    out.unlink()
    return words, json.loads(report.read_text()), raw, command


def sat_equals_plain(words):
    """Every .sat column equals the column of the same form without .sat."""
    off = 0
    for _, cols, n in SHAPES:
        off += n
        out = words[off:off + n * cols]
        off += n * cols
        for j in range(0, cols, 2):
            if out[j::cols] != out[j + 1::cols]:
                return False
    return off == len(words)


def main():
    cc, library, opt = sys.argv[1:]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    sys.path.insert(0, str(HERE))
    import generate
    with tempfile.TemporaryDirectory() as path:
        work = Path(path)
        source = work / 'cvt_sat.cu'
        run(work, sys.executable, '-IB', HERE / 'generate.py', source, HERE / 'template.cu', capture_output=True)
        text = source.read_text()
        need(hashlib.sha256(text.encode()).hexdigest() == GOLD['source']['cvt_sat.cu'], 'generated source differs from the captured one')
        words, report, raw, command = build(work, flags, library, 'cvt', text)
        forms = list(generate.forms())
        expected = {op: 1 for f in forms for op in f[1:3]}
        need(len(forms) == 80 and report == {'lowered': expected, 'refused': {}}, report)
        digest = hashlib.sha256(words.tobytes()).hexdigest()
        need(digest == GOLD['sha256']['cvt_sat.out'], 'emulator differs from the GB10 words: ' + digest)
        need(sat_equals_plain(words), '.sat differs from the plain form')
        changed = {}
        for name, (old, new) in MUTANTS.items():
            need(text.count(old) == 1, 'cannot locate ' + old)
            mutant, _, _, _ = build(work, flags, library, 'mutant', text.replace(old, new))
            changed[name] = sum(a != b for a, b in zip(words, mutant))
        print(json.dumps(changed))
        need(all(changed.values()) and changed == GOLD['mutants'], f'mutants {changed}, expected {GOLD["mutants"]}')
        original = raw.read_text()
        anchor = 'cvt.rzi.sat.u8.f32 %0'
        need(original.count(anchor) == 1, 'cannot introduce an unsupported variant')
        for invalid in REFUSED:
            raw.write_text(original.replace(anchor, invalid + ' %0', 1))
            refused = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=240)
            need(refused.returncode == 1 and f'unsupported PTX {invalid}' in refused.stderr, (invalid, refused.stderr[-300:]))
    print(f'80 cvt .sat forms and their 80 plain forms match GB10 on {len(words):,} words; .sat equals plain everywhere; '
          f'{len(MUTANTS)} wrong sources rejected; {len(REFUSED)} invalid forms refused')


if __name__ == '__main__':
    main()
