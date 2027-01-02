#!/usr/bin/env python3
"""What a surface's memory holds after a refused Trap write, from a relocated install.

Each write runs in a process of its own on a file mapped MAP_SHARED; after the stop every byte of the texels and of the
256-byte guards on both sides is read. For all 7 shapes and every axis, a Trap write below and above the range must stop
with "surface boundary trap" and leave every word as it was; one legal write changes exactly its 4 bytes. Control: an
emulator that stores before it refuses (here a Clamp write at the same place, then the Trap write) must be refused.
On a GB10 these writes fault with 700 (the surface_*_trap_*_write fixtures); its context is then lost, so the bytes after
the fault cannot be read there, and the emulator's contract is that nothing was stored. check.py BUILD-DIR [CONFIG]"""
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
TEXT = (ROOT / 'shapes.h').read_text()
SHAPES = [(n, int(k, 16), int(w), int(h), int(d)) for n, k, w, h, d in
          re.findall(r'\{"(\w+)", (0x[0-9A-F]+), (\d+), (\d+), (\d+)\}', TEXT)]
GUARD = int(re.search(r'kGuard = (\d+)', TEXT)[1])
VALUE = int(re.search(r'kValue = (0x[0-9A-F]+)u', TEXT)[1], 16).to_bytes(4, 'little')


def cases(w, h, d):
    """(x bytes, y, z) of Trap writes outside the range, one below and one above on each axis the shape has"""
    inside = (4, min(1, h - 1), min(1, d - 1))
    out = [(-4,) + inside[1:], (4 * w,) + inside[1:]]
    if h > 1:
        out += [(inside[0], -1, inside[2]), (inside[0], h, inside[2])]
    if d > 1:
        out += [inside[:2] + (-1,), inside[:2] + (d,)]
    return inside, out


def seed(size):
    return bytes((i * 37 + 11) & 0xff for i in range(size))


def consumer(build, config, work):
    staged, prefix, out = work / 'staged', work / 'relocated', work / 'consumer-build'
    subprocess.run(['cmake', '--install', str(build), '--prefix', str(staged)] + (['--config', config] if config else []), check=True, capture_output=True)
    shutil.copytree(staged, prefix)
    shutil.rmtree(staged)
    subprocess.run(['cmake', '-S', str(ROOT / 'consumer'), '-B', str(out), f'-DCMAKE_PREFIX_PATH={prefix}', f'-DCMAKE_BUILD_TYPE={config or "Release"}'], check=True, capture_output=True)
    subprocess.run(['cmake', '--build', str(out)], check=True, capture_output=True)
    return out / 'surface_trap_write_after_consumer'


def run(exe, path, index, at, mode, total):
    original = seed(total)
    path.write_bytes(original)
    done = subprocess.run([str(exe), str(path), str(index), *map(str, at), mode], capture_output=True)
    return done, original, path.read_bytes()


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))  # no crash reporter for the expected stops
    build, config = Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) == 3 else ''
    refused = controls = 0
    with tempfile.TemporaryDirectory(prefix='surface_trap_write_after_') as tmp:
        work = Path(tmp)
        exe, path = consumer(build, config, work), work / 'memory.bin'
        for index, (name, _, w, h, d) in enumerate(SHAPES):
            data = 4 * w * h * d
            total = data + 2 * GUARD
            inside, outside = cases(w, h, d)
            done, original, after = run(exe, path, index, inside, 'clean', total)
            place = GUARD + ((inside[2] * h + inside[1]) * w + inside[0] // 4) * 4
            want = original[:place] + VALUE + original[place + 4:]
            if done.returncode or after != want:
                raise SystemExit(f'{name} legal write at {inside}: exit {done.returncode}, {sum(a != b for a, b in zip(after, original))} bytes changed')
            for at in outside:
                done, original, after = run(exe, path, index, at, 'clean', total)
                if done.returncode != -signal.SIGABRT or b'surface boundary trap' not in done.stderr:
                    raise SystemExit(f'{name} Trap write at {at}: expected the boundary stop, got {done.returncode}')
                if after != original:
                    changed = [i for i in range(total) if after[i] != original[i]]
                    raise SystemExit(f'{name} Trap write at {at}: {len(changed)} bytes changed after the stop, first at {changed[0]}')
                refused += 1
                # Control: store first, then stop. The same comparison must see the stored word.
                done, original, after = run(exe, path, index, at, 'storefirst', total)
                if done.returncode != -signal.SIGABRT or after == original:
                    raise SystemExit(f'{name} at {at}: the store-first control was not refused')
                controls += 1
    words = sum((4 * w * h * d + 2 * GUARD) // 4 for _, _, w, h, d in SHAPES)
    print(f'PASS: {refused} Trap writes outside {len(SHAPES)} shapes stop and leave every word as it was '
          f'({words} words per pass of all shapes, texels and guards); {len(SHAPES)} legal writes change exactly 4 bytes; '
          f'{controls} store-first controls are refused')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
