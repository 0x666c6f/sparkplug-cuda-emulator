#!/usr/bin/env python3
"""The Trap writes of surface_2d_trap_x_high_write and the memory after the stop, from a relocated install, against the
words of GB10 job 2341 (../surface_2d_trap_x_high_write/gb10_results.txt).

For each of the three positive-X probes (x bytes 16, 20, 2147483644; y 1):
- The Trap write stops with "surface boundary trap" (GB10: 700) and leaves the 12 words exactly as the seeded surface
  the GB10 gives (the final words of its zero case), and the fixture's 16-byte guards (0x36, 0xD6) as they were.
- The Clamp write of the same value at the same place gives the GB10's clamp payload for that probe.
- Control: an emulator that stores before it refuses (the Clamp write, then the Trap write) is refused.
A GB10 loses its context at the fault, so the bytes after the stop are the emulator's contract.
check.py BUILD-DIR [CONFIG]"""
from pathlib import Path
import resource
import shutil
import signal
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
GB10 = ROOT.parent / 'surface_2d_trap_x_high_write' / 'gb10_results.txt'
PREFIX, SUFFIX = b'\x36' * 16, b'\xd6' * 16
PROBES = 3


def gb10():
    cases = {}
    for line in GB10.read_text().splitlines():
        if line.startswith('case='):
            kv = dict(t.split('=', 1) for t in line.split() if '=' in t)
            cases[kv['case']] = kv
    words = lambda text: struct.pack('<12I', *(int(w, 16) for w in text.split(',')))
    if [cases[f'trap_{i}']['cuda_err'] for i in range(PROBES)] != ['700'] * PROBES or cases['zero']['dims'] != '4x3':
        raise SystemExit('GB10 job 2341: every Trap probe must fault with 700')
    seed = words(cases['zero']['final'])
    if struct.unpack('<12I', seed) != tuple(0xB2160000 | (y << 8) | x for y in range(3) for x in range(4)):
        raise SystemExit('GB10 job 2341: the seeded surface differs from the fixture seed')
    clamps = [words(cases['clamp'][f'p{i}_payload']) for i in range(PROBES)]
    for i in range(PROBES):
        if (cases['clamp'][f'p{i}_x'], cases['clamp'][f'p{i}_y']) != (('16', '20', '2147483644')[i], '1'):
            raise SystemExit(f'GB10 job 2341: probe {i} is not at the fixture place')
    return seed, clamps


def consumer(build, config, work):
    staged, prefix, out = work / 'staged', work / 'relocated', work / 'consumer-build'
    subprocess.run(['cmake', '--install', str(build), '--prefix', str(staged)] + (['--config', config] if config else []), check=True, capture_output=True)
    shutil.copytree(staged, prefix)
    shutil.rmtree(staged)
    subprocess.run(['cmake', '-S', str(ROOT / 'consumer'), '-B', str(out), f'-DCMAKE_PREFIX_PATH={prefix}', f'-DCMAKE_BUILD_TYPE={config or "Release"}'], check=True, capture_output=True)
    subprocess.run(['cmake', '--build', str(out)], check=True, capture_output=True)
    return out / 'surface_2d_trap_x_high_write_after_consumer'


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))  # no crash reporter for the expected stops
    seed, clamps = gb10()
    with tempfile.TemporaryDirectory(prefix='surface_2d_trap_x_high_write_after_') as tmp:
        work = Path(tmp)
        exe, path = consumer(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) == 3 else '', work), work / 'memory.bin'

        def run(probe, mode):
            path.write_bytes(PREFIX + seed + SUFFIX)
            done = subprocess.run([str(exe), str(path), str(probe), mode], capture_output=True)
            return done, path.read_bytes()

        for probe in range(PROBES):
            done, after = run(probe, 'trap')
            if done.returncode != -signal.SIGABRT or b'surface boundary trap' not in done.stderr:
                raise SystemExit(f'trap_{probe}: expected the boundary stop, got {done.returncode}')
            if after != PREFIX + seed + SUFFIX:
                raise SystemExit(f'trap_{probe}: memory changed after the stop')
            done, after = run(probe, 'clamp')
            if done.returncode or after != PREFIX + clamps[probe] + SUFFIX:
                raise SystemExit(f'clamp p{probe}: memory differs from GB10 job 2341 (exit {done.returncode})')
            done, after = run(probe, 'storefirst')
            if done.returncode != -signal.SIGABRT or after == PREFIX + seed + SUFFIX:
                raise SystemExit(f'probe {probe}: the store-first control was not refused')
            print(f'probe {probe}: Trap stops (GB10 700), 12 words and guards unchanged; Clamp equals GB10; store-first refused')
    print('PASS')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
