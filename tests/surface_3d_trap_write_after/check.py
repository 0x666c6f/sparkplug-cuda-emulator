#!/usr/bin/env python3
"""The Trap write of one surface_3d_trap_* fixture and the memory after the stop, from a relocated install, against the
words of that fixture's GB10 capture (../surface_3d_trap_<FIXTURE>/captures/job<N>_results.txt).

- The Trap write, with the mode given and with the default mode, stops with "surface boundary trap" (GB10: 700) and
  leaves the 18 words exactly as the GB10 baseline and both 16-byte guards as they were.
- The Clamp write at the same place gives the GB10's payload.
- Control: an emulator that stores before it refuses (the Clamp write, then the Trap write) is refused.
A GB10 loses its context at the fault, so the bytes after the stop are the emulator's contract.
check.py FIXTURE BUILD-DIR [CONFIG]"""
from pathlib import Path
import hashlib
import resource
import shutil
import signal
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
# fixture: GB10 job, prefix and suffix guard byte, the value written, the Trap place (x bytes, y, z)
FIXTURES = {
    'x_low': (933, 0xC7, 0x7C, 'BEEF0456', (-4, 1, 1)),
    'x_high': (948, 0xD6, 0x6D, 'D00D0789', (12, 0, 2)),
    'y_low': (903, 0xA9, 0x9A, 'FACEB00C', (4, -1, 1)),
    'y_high': (919, 0xB8, 0x8B, 'CAFE0123', (8, 2, 1)),
    'z_low': (882, 0xF6, 0x6F, 'FEEDFACE', (8, 0, -1)),
}


def gb10(name, job):
    folder = ROOT.parent / f'surface_3d_trap_{name}' / 'captures'
    lines = (folder / f'job{job}_results.txt').read_text().splitlines()
    want_sha = (folder / f'job{job}_baseline.sha256').read_text().split()[0]
    fields = lambda line: dict(t.split('=', 1) for t in line.split()[1:] if '=' in t)
    base = fields(next(l for l in lines if l.startswith('baseline:')))
    clamp = fields(next(l for l in lines if 'case=wrong_boundary_clamp_write' in l))
    traps = [fields(l) for l in lines if l.startswith('trap:') and '_write_' in l]
    words = lambda text: struct.pack('<18I', *(int(w, 16) for w in text.split(',')))
    baseline = words(base['payload'])
    if hashlib.sha256(baseline).hexdigest() != want_sha or base['dims'] != '3x2x3':
        raise SystemExit(f'job {job}: baseline differs from its digest')
    if sorted(t['case'] for t in traps) != ['trap_write_default', 'trap_write_explicit'] or any(t['sync_err'] != '700' for t in traps):
        raise SystemExit(f'job {job}: both Trap writes must fault with 700')
    return baseline, words(clamp['payload'])


def consumer(build, config, work):
    staged, prefix, out = work / 'staged', work / 'relocated', work / 'consumer-build'
    subprocess.run(['cmake', '--install', str(build), '--prefix', str(staged)] + (['--config', config] if config else []), check=True, capture_output=True)
    shutil.copytree(staged, prefix)
    shutil.rmtree(staged)
    subprocess.run(['cmake', '-S', str(ROOT / 'consumer'), '-B', str(out), f'-DCMAKE_PREFIX_PATH={prefix}', f'-DCMAKE_BUILD_TYPE={config or "Release"}'], check=True, capture_output=True)
    subprocess.run(['cmake', '--build', str(out)], check=True, capture_output=True)
    return out / 'surface_3d_trap_write_after_consumer'


def main():
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in FIXTURES:
        raise SystemExit(__doc__)
    name = sys.argv[1]
    job, pre, suf, value, at = FIXTURES[name]
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))  # no crash reporter for the expected stops
    baseline, clamped = gb10(name, job)
    guards = lambda data: bytes([pre]) * 16 + data + bytes([suf]) * 16
    with tempfile.TemporaryDirectory(prefix=f'surface_3d_trap_{name}_write_after_') as tmp:
        work = Path(tmp)
        exe, path = consumer(Path(sys.argv[2]).resolve(), sys.argv[3] if len(sys.argv) == 4 else '', work), work / 'memory.bin'

        def run(mode):
            path.write_bytes(guards(baseline))
            done = subprocess.run([str(exe), str(path), value, *map(str, at), mode], capture_output=True)
            return done, path.read_bytes()

        for mode in ('explicit', 'default'):
            done, after = run(mode)
            if done.returncode != -signal.SIGABRT or b'surface boundary trap' not in done.stderr:
                raise SystemExit(f'{name} Trap write ({mode} mode): expected the boundary stop, got {done.returncode}')
            if after != guards(baseline):
                raise SystemExit(f'{name} Trap write ({mode} mode): memory changed after the stop')
            print(f'{name} trap_write_{mode}: stops (GB10 job {job}: 700); 18 words equal the GB10 baseline, both guards intact')
        done, after = run('clamp')
        if done.returncode or after != guards(clamped):
            raise SystemExit(f'{name} Clamp write: memory differs from GB10 job {job} (exit {done.returncode})')
        print(f'{name} clamp: the 18 words and the guards are as GB10 job {job}')
        done, after = run('storefirst')
        if done.returncode != -signal.SIGABRT or after == guards(baseline):
            raise SystemExit(f'{name}: the store-first control was not refused')
        print(f'{name} storefirst: an emulator that stores before it refuses is refused')
    print('PASS')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
