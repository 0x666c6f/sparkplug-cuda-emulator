# SPDX-License-Identifier: Apache-2.0
"""Lanes that wait with ld.volatile.global or an ordered atom have to let the lane they wait for run.

Builds run.cu through tools/inline_ptx.py and runs it on the emulator, compared byte for byte with gb10.txt (GB10,
the same source built by nvcc for sm_121a). Negative control: --never waits for a word that nobody writes; the
emulator has to stop with its diagnostic for every form well within the time limit, not loop for ever.
"""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import inline_ptx  # noqa: E402

FORMS = ('ld.volatile.global.u32', 'ld.volatile.global.v4.u32', 'ld.volatile.global.u64',
         'atom.relaxed.gpu.global.or.b32', 'atom.acquire.gpu.global.add.u64',
         'atom.relaxed.gpu.global.cas.b32', 'atom.acquire.gpu.global.cas.b64')
NEVER = 'what they wait for never comes'
LIMIT = 60  # seconds per run; a lane that never lets the others run takes all of it


def need(condition, message):
    if not condition:
        sys.exit(message)


def build(compiler, lib, opt, work):
    raw, low, exe = work / 'run.raw.ii', work / 'run.low.ii', work / 'run.bin'
    subprocess.run([compiler, '-E', '-P', '-x', 'c++', '-std=c++20', '-DCUDA_EMULATOR_TRANSLATE_PTX', f'-O{opt}',
                    f'-I{ROOT}', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu" / "include"}',
                    '-include', str(ROOT / 'emu' / 'ptx_traps.h'), str(HERE / 'run.cu'), '-o', str(raw)], check=True)
    text, report = inline_ptx.translate(raw.read_text(encoding='utf-8'), strict=True)
    need(not report['refused'], f'refused: {report["refused"]}')
    lowered = set(report['lowered'])
    need(set(FORMS) <= lowered, f'not lowered: {sorted(set(FORMS) - lowered)}')
    low.write_text(text, encoding='utf-8')
    subprocess.run([compiler, '-x', 'c++-cpp-output', '-std=c++20', f'-O{opt}', str(low), '-x', 'none', lib,
                    '-pthread', '-o', str(exe)], check=True)
    return exe


def run(exe, *args):
    try:
        return subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=LIMIT)
    except subprocess.TimeoutExpired:
        sys.exit(f'{exe.name} {" ".join(args)}: still waiting after {LIMIT} s; a waiting lane never lets the others run')


def main():
    need(len(sys.argv) == 4, f'usage: {sys.argv[0]} <compiler> <libcuda_emulator_sim> <opt_level>')
    compiler, lib, opt = sys.argv[1:]
    gb10 = (HERE / 'gb10.txt').read_text(encoding='utf-8')
    lines = gb10.splitlines()
    need(len(lines) == 2 * len(FORMS) and all(line.split()[2:] == ['done', '1'] for line in lines),
         'gb10.txt: expected every form and order done with value 1')
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(compiler, lib, opt, Path(tmp))
        out = run(exe)
        need(out.returncode == 0, f'run failed ({out.returncode}): {out.stderr[-400:]}')
        need(out.stdout == gb10, f'differs from GB10:\n{out.stdout}')
        # Deliberately wrong control: a capture with one form missing has to differ.
        wrong = gb10.replace('cas.b64 warp1_waits_warp0 done 1', 'cas.b64 warp1_waits_warp0 missing 0')
        need(wrong != gb10 and out.stdout != wrong, 'the wrong control is not detected')
        never = run(exe, '--never')
        need(never.returncode != 0 and NEVER in never.stderr,
             f'--never: expected the emulator to stop with "{NEVER}", got {never.returncode}: {never.stderr[-400:]}')
    print(f'{len(lines)} waits match GB10 (sha256 {hashlib.sha256(gb10.encode()).hexdigest()[:16]}); '
          f'a wait for nothing stops with the diagnostic')


main()
