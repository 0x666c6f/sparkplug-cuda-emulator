# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 job 779 3-level 1D uint2 mipmap snapshots with the installed package."""
import argparse
import base64
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess as sp
import tempfile


SNAP_BYTES = 28 * 8  # 224 bytes (L0=128 B, L1=64 B, L2=32 B)


def need(ok, message):
    if not ok:
        raise SystemExit(message)


def verify_gb10_api_records(status_text):
    lines = [line.strip() for line in status_text.splitlines() if line.strip() and not line.startswith('#')]
    required = [
        'cudaArrayGetInfo[level=0] status=0 (cudaSuccess) extent=16x0x0 channel=(32,32,0,0,kind=1) flags=0x2',
        'cudaArrayGetInfo[level=1] status=0 (cudaSuccess) extent=8x0x0 channel=(32,32,0,0,kind=1) flags=0x2',
        'cudaArrayGetInfo[level=2] status=0 (cudaSuccess) extent=4x0x0 channel=(32,32,0,0,kind=1) flags=0x2',
        'cudaCreateSurfaceObject[level=1] status=0 (cudaSuccess) handle_non_zero=1',
        'cudaGetSurfaceObjectResourceDesc[level=1] status=0 (cudaSuccess) resType=0 array_match=1',
        'cudaDestroySurfaceObject[level=1] status=0 (cudaSuccess)',
    ]
    for entry in required:
        need(entry in lines, f'missing GB10 job 779 API record: {entry}')
    api_lines = [line for line in lines if 'status=' in line]
    need(len(api_lines) == 23, f'expected 23 GB10 API status lines, got {len(api_lines)}')
    need(all('status=0 (cudaSuccess)' in line for line in api_lines),
         'unexpected non-zero status in GB10 job 779 status record')
    return len(api_lines)


def diff_post_snapshot(actual_post, expected_post):
    actual = struct.unpack('<56I', actual_post)
    expected = struct.unpack('<56I', expected_post)
    diffs = []
    for lv, width, base_texel in ((0, 16, 0), (1, 8, 16), (2, 4, 24)):
        for x in range(width):
            t = base_texel + x
            a = actual[2 * t:2 * t + 2]
            e = expected[2 * t:2 * t + 2]
            if a != e:
                diffs.append(f'level {lv} x={x}: expected ({e[0]:08x},{e[1]:08x}), got ({a[0]:08x},{a[1]:08x})')
    return diffs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', nargs='?', type=Path)
    parser.add_argument('build_config', nargs='?', default='')
    parser.add_argument('--prefix', type=Path)
    parser.add_argument('--config', default='')
    parser.add_argument('--part', choices=('read', 'write'), required=True)
    parser.add_argument('--exe', type=Path, help='a consumer built in the build tree (the in-tree twin)')
    args = parser.parse_args()
    if not args.exe and bool(args.build_dir) == bool(args.prefix):
        parser.error('specify a build directory or --prefix')
    config = args.config or args.build_config or 'Release'

    here = Path(__file__).resolve().parent
    captures = here / 'captures'
    expected_bytes = base64.b64decode((captures / 'job779_snapshots.bin.b64').read_bytes())
    expected_digest = (captures / 'job779_snapshots.sha256').read_text().strip()
    expected_obs = (captures / 'job779_observed.txt').read_text().strip().splitlines()
    expected_wrong = (captures / 'job779_wrong_level.txt').read_text().strip().splitlines()

    need(len(expected_bytes) == 448 and hashlib.sha256(expected_bytes).hexdigest() == expected_digest,
         'job 779 snapshot golden digest mismatch')
    need(len(expected_wrong) == 2, 'unexpected job 779 wrong-level control manifest')
    gb10_status_count = verify_gb10_api_records((captures / 'job779_api_statuses.txt').read_text())

    with tempfile.TemporaryDirectory(prefix='surface-mipmap-1d-') as tmp:
        work = Path(tmp)
        if args.exe:
            prefix = None
        elif args.prefix:
            prefix = args.prefix.resolve()
        else:
            initial = work / 'install'
            prefix = work / 'relocated'
            install_config = ['--config', args.build_config] if args.build_config else []
            sp.run(['cmake', '--install', str(args.build_dir.resolve()), '--prefix', str(initial),
                    *install_config], check=True, stdout=sp.DEVNULL)
            shutil.move(initial, prefix)
            sp.run(['python3', '-IB', str(here.parents[1] / 'tools' / 'check_core.py'),
                    '--package', str(prefix)], check=True)

        consumer_build = work / 'consumer-build'
        launcher = os.environ.get('SCCACHE')
        cache_args = [f'-DCMAKE_CXX_COMPILER_LAUNCHER={launcher}'] if launcher else []
        args.exe or sp.run(['cmake', '-S', str(here / 'consumer'), '-B', str(consumer_build),
                f'-DCMAKE_BUILD_TYPE={config}', f'-DCMAKE_PREFIX_PATH={prefix}', *cache_args],
               check=True, stdout=sp.DEVNULL)
        args.exe or sp.run(['cmake', '--build', str(consumer_build), '--parallel', '4'],
               check=True, stdout=sp.DEVNULL)

        exe = args.exe.resolve() if args.exe else consumer_build / 'surface_mipmap_1d_consumer'
        snap_out = work / 'cpu_snapshots.bin'
        stdout_lines = sp.check_output([str(exe), str(snap_out)], text=True, timeout=30).splitlines()
        need(stdout_lines[0] == 'surface_object_lifecycle=ABSENT_IN_EMULATOR',
             f'expected separated CPU lifecycle marker, got: {stdout_lines[:1]}')
        need(args.part == 'write' or stdout_lines[1:] == expected_obs,
             f'surf1D observations mismatch: expected {expected_obs}, got {stdout_lines[1:]}')
        if args.part == 'read':
            print(f'{config}: read part: {len(expected_obs)} surface read observation lines equal to GB10 job 779')
            return

        actual_bytes = snap_out.read_bytes()
        need(actual_bytes == expected_bytes,
             f'snapshot bytes mismatch: expected sha256={expected_digest}, '
             f'got sha256={hashlib.sha256(actual_bytes).hexdigest()}')
        # Explicitly verify untouched Level 0 (128 B) and Level 2 (32 B)
        need(actual_bytes[SNAP_BYTES:SNAP_BYTES + 128] == actual_bytes[:128], 'L0 was modified')
        need(actual_bytes[SNAP_BYTES + 192:SNAP_BYTES + 224] == actual_bytes[192:224], 'L2 was modified')

        wrong_out = work / 'wrong_level.bin'
        wrong_lines = sp.check_output(
            [str(exe), str(wrong_out), '--wrong-level'], text=True, timeout=30).splitlines()
        need(wrong_lines[0] == 'surface_object_lifecycle=ABSENT_IN_EMULATOR',
             'wrong-level run missing separated lifecycle marker')
        wrong_bytes = wrong_out.read_bytes()
        need(wrong_bytes[:SNAP_BYTES] == expected_bytes[:SNAP_BYTES], 'wrong-level initial mismatch')
        diffs = diff_post_snapshot(wrong_bytes[SNAP_BYTES:], expected_bytes[SNAP_BYTES:])
        need(diffs == expected_wrong,
             f'wrong-level control mismatch: expected {expected_wrong}, got {diffs}')

        print(f'{config}: 448/448 GB10 job 779 bytes (2x224 B) and untouched L0/L2 match '
              f'(SHA-256 {expected_digest[:16]}); wrong-level control rejected (2/2 diffs); '
              f'{gb10_status_count}/23 GB10 API/resource statuses separated from CPU staged I/O')


if __name__ == '__main__':
    main()
