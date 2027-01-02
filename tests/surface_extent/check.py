#!/usr/bin/env python3
"""Relocated installed-consumer replay of emu::surface::extent against what a GB10 gave for suq.width, suq.height and
suq.depth (gb10_results.txt, gpuq gate job 2502). check.py AXIS BUILD-DIR [CONFIG], AXIS one of width height depth."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SHAPES = ('1d', '1d16', '2d', '2d16', '3d', 'a1d', 'a2d', 'cube', 'acube')
AXES = ('width', 'height', 'depth')


def parse(text):
    out = {}
    for line in text.splitlines():
        kv = dict(t.split('=', 1) for t in line.split() if '=' in t)
        if 'shape' in kv:
            out[kv['shape']] = {a: int(kv[a]) for a in AXES}
    if tuple(out) != SHAPES:
        raise SystemExit(f'expected the shapes {SHAPES}, got {tuple(out)}')
    return out


def run_cmd(cmd):
    return subprocess.run([str(c) for c in cmd], check=True, text=True, capture_output=True)


def main():
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in AXES:
        raise SystemExit(f'usage: {sys.argv[0]} width|height|depth <build-dir> [config]')
    axis, build_dir = sys.argv[1], Path(sys.argv[2]).resolve()
    config = sys.argv[3] if len(sys.argv) == 4 else ''
    gb10 = parse((ROOT / 'gb10_results.txt').read_text())
    want = {s: gb10[s][axis] for s in SHAPES}
    with tempfile.TemporaryDirectory(prefix=f'surface_extent_{axis}_') as tmp:
        work = Path(tmp)
        staged, prefix = work / 'staged', work / 'relocated'
        cmd = ['cmake', '--install', build_dir, '--prefix', staged]
        if config:
            cmd += ['--config', config]
        run_cmd(cmd)
        shutil.copytree(staged, prefix)
        shutil.rmtree(staged)
        consumer = work / 'consumer-build'
        run_cmd(['cmake', '-S', ROOT / 'consumer', '-B', consumer, f'-DCMAKE_PREFIX_PATH={prefix}',
                 f'-DCMAKE_BUILD_TYPE={config or "Release"}'])
        run_cmd(['cmake', '--build', consumer])
        exe = consumer / 'surface_extent_consumer'
        got = parse(run_cmd([exe]).stdout)
        have = {s: got[s][axis] for s in SHAPES}
        if have != want:
            raise SystemExit(f'{axis}: emulator {have} differs from GB10 {want}')
        # Mutation control: each other axis, taken for this one, must fail the same comparison.
        for other in AXES:
            if other != axis and {s: got[s][other] for s in SHAPES} == want:
                raise SystemExit(f'{axis}: the {other} values would pass for it')
        # A surface object that is gone fails closed.
        gone = subprocess.run([str(exe), 'expired'], capture_output=True, text=True)
        if gone.returncode >= 0 or 'invalid or expired surface object' not in gone.stderr:
            raise SystemExit(f'expired surface object did not stop: rc={gone.returncode} {gone.stderr.strip()}')
    print(f'PASS: emu::surface::extent {axis} {have} equal to GB10 gate job 2502 suq.{axis}; the other two axes are '
          'rejected for it, and an expired object stops')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
