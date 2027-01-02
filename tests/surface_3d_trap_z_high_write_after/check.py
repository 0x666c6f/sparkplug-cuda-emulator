#!/usr/bin/env python3
"""The high-Z Trap write of surface_3d_trap_z_high and the memory after the stop, from a relocated install, against the
words of GB10 job 863 (../surface_3d_trap_z_high/captures/job863_results.txt).

- The Trap write at z = 3, with the mode given and with the default mode, stops with "surface boundary trap" (GB10: 700)
  and leaves the 18 words exactly as job 863's baseline and both 16-byte guards (0xE5, 0x5E) as they were.
- The Clamp write at the same place and the legal write at z = 2 change word 16 to c0def00d, as job 863's payloads.
- Control: an emulator that stores before it refuses (the Clamp write, then the Trap write) is refused.
The GB10 gives the fault and the words of the writes that complete; after a fault its context is gone, so the bytes
after the stop are the emulator's own contract. check.py BUILD-DIR [CONFIG]"""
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
CAPTURE = ROOT.parent / 'surface_3d_trap_z_high' / 'captures' / 'job863_results.txt'
BASELINE_SHA = '987703eb4d332ebbd6b61ab9d5a309ebc512da4a0a9a0aa1da7e6487b19783bb'
PREFIX, SUFFIX = b'\xe5' * 16, b'\x5e' * 16


def gb10():
    lines = CAPTURE.read_text().splitlines()
    fields = lambda line: dict(t.split('=', 1) for t in line.split()[1:] if '=' in t)
    base = fields(next(l for l in lines if l.startswith('baseline:')))
    clamp = fields(next(l for l in lines if 'case=wrong_boundary_clamp_write' in l))
    legal = fields(next(l for l in lines if 'case=wrong_axis_last_legal_z' in l))
    traps = [fields(l) for l in lines if l.startswith('trap:') and 'write' in l]
    words = lambda text: struct.pack('<18I', *(int(w, 16) for w in text.split(',')))
    baseline = words(base['payload'])
    if hashlib.sha256(baseline).hexdigest() != BASELINE_SHA or base['dims'] != '3x2x3':
        raise SystemExit('job 863 baseline differs from its digest')
    if sorted(t['case'] for t in traps) != ['trap_write_default', 'trap_write_explicit'] or any(t['sync_err'] != '700' for t in traps):
        raise SystemExit('job 863 does not have both Trap writes faulting with 700')
    return baseline, words(clamp['payload']), words(legal['payload'])


def consumer(build, config, work):
    staged, prefix, out = work / 'staged', work / 'relocated', work / 'consumer-build'
    subprocess.run(['cmake', '--install', str(build), '--prefix', str(staged)] + (['--config', config] if config else []), check=True, capture_output=True)
    shutil.copytree(staged, prefix)
    shutil.rmtree(staged)
    subprocess.run(['cmake', '-S', str(ROOT / 'consumer'), '-B', str(out), f'-DCMAKE_PREFIX_PATH={prefix}', f'-DCMAKE_BUILD_TYPE={config or "Release"}'], check=True, capture_output=True)
    subprocess.run(['cmake', '--build', str(out)], check=True, capture_output=True)
    return out / 'surface_3d_trap_z_high_write_after_consumer'


def run(exe, path, baseline, mode):
    path.write_bytes(PREFIX + baseline + SUFFIX)
    done = subprocess.run([str(exe), str(path), mode], capture_output=True)
    return done, path.read_bytes()


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))  # no crash reporter for the expected stops
    baseline, clamped, legal = gb10()
    with tempfile.TemporaryDirectory(prefix='surface_3d_trap_z_high_write_after_') as tmp:
        work = Path(tmp)
        exe, path = consumer(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) == 3 else '', work), work / 'memory.bin'
        for mode in ('explicit', 'default'):
            done, after = run(exe, path, baseline, mode)
            if done.returncode != -signal.SIGABRT or b'surface boundary trap' not in done.stderr:
                raise SystemExit(f'Trap write ({mode} mode): expected the boundary stop, got {done.returncode}')
            if after != PREFIX + baseline + SUFFIX:
                raise SystemExit(f'Trap write ({mode} mode): memory changed after the stop')
            print(f'trap_write_{mode}: stops (GB10 job 863: 700); 18 words equal the GB10 baseline and both guards are intact')
        for mode, want in (('clamp', clamped), ('legal', legal)):
            done, after = run(exe, path, baseline, mode)
            if done.returncode or after != PREFIX + want + SUFFIX:
                raise SystemExit(f'{mode} write: memory differs from GB10 job 863 (exit {done.returncode})')
            print(f'{mode}: word 16 becomes c0def00d and the other 17 words and the guards are as GB10 job 863')
        done, after = run(exe, path, baseline, 'storefirst')
        if done.returncode != -signal.SIGABRT or after == PREFIX + baseline + SUFFIX:
            raise SystemExit('the store-first control was not refused')
        print('storefirst: an emulator that stores before it refuses is refused (word 16 changed after the stop)')
    print('PASS')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
