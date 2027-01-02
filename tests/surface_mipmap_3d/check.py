# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 job 709 3D mipmapped surface snapshots with the installed package."""
import argparse
import base64
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess as sp
import tempfile


SNAP_WORDS = 72  # 4*4*4 + 2*2*2
SNAP_BYTES = SNAP_WORDS * 4  # 288


def need(ok, message):
    if not ok:
        raise SystemExit(message)


def verify_gb10_api_and_refusal_records(status_text):
    lines = [line.strip() for line in status_text.splitlines() if line.strip() and not line.startswith('#')]
    required = [
        'refused_3D_textureGather status=1 (cudaErrorInvalidValue)',
        'refused_3D_height0 status=1 (cudaErrorInvalidValue)',
        'refused_level_oob status=1 (cudaErrorInvalidValue)',
        'cudaArrayGetInfo[level=0] status=0 (cudaSuccess) extent=4x4x4 channel=(32,0,0,0,kind=1) flags=0x2',
        'cudaArrayGetInfo[level=1] status=0 (cudaSuccess) extent=2x2x2 channel=(32,0,0,0,kind=1) flags=0x2',
        'cudaCreateSurfaceObject[level=0] status=0 (cudaSuccess) handle_non_zero=1',
        'cudaGetSurfaceObjectResourceDesc[level=0] status=0 (cudaSuccess) resType=0 array_match=1',
        'cudaDestroySurfaceObject[level=0] status=0 (cudaSuccess)',
        'cudaCreateSurfaceObject[level=1] status=0 (cudaSuccess) handle_non_zero=1',
        'cudaGetSurfaceObjectResourceDesc[level=1] status=0 (cudaSuccess) resType=0 array_match=1',
        'cudaDestroySurfaceObject[level=1] status=0 (cudaSuccess)',
    ]
    for entry in required:
        need(entry in lines, f'missing GB10 job 709 API/refusal record: {entry}')
    api_lines = [line for line in lines if 'status=' in line]
    need(len(api_lines) == 21, f'expected 21 GB10 API/refusal lines, got {len(api_lines)}')
    return len(api_lines)


def diff_post_level0(actual_post, expected_post):
    actual = struct.unpack(f'<{SNAP_WORDS}I', actual_post)
    expected = struct.unpack(f'<{SNAP_WORDS}I', expected_post)
    diffs = []
    for z in range(4):
        for cell in range(16):
            idx = z * 16 + cell
            if actual[idx] != expected[idx]:
                diffs.append(f'level 0 slice {z} cell ({cell % 4},{cell // 4}): '
                             f'expected {expected[idx]:08x}, got {actual[idx]:08x}')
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
    expected_bytes = base64.b64decode((captures / 'job709_snapshots.bin.b64').read_bytes())
    expected_digest = (captures / 'job709_snapshots.sha256').read_text().strip()
    expected_obs = (captures / 'job709_observed.txt').read_text().strip().splitlines()
    expected_wrong = (captures / 'job709_wrong_stride.txt').read_text().strip().splitlines()[1:]

    need(len(expected_bytes) == 576 and hashlib.sha256(expected_bytes).hexdigest() == expected_digest,
         'job 709 snapshot golden digest mismatch')
    need(len(expected_wrong) == 2, 'unexpected job 709 wrong-slice-stride control manifest')
    gb10_status_count = verify_gb10_api_and_refusal_records(
        (captures / 'job709_api_statuses.txt').read_text())

    with tempfile.TemporaryDirectory(prefix='surface-mipmap-3d-') as tmp:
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

        exe = args.exe.resolve() if args.exe else consumer_build / 'surface_mipmap_3d_consumer'
        snap_out = work / 'cpu_snapshots.bin'
        stdout_lines = sp.check_output([str(exe), str(snap_out)], text=True, timeout=30).splitlines()
        need(stdout_lines[0] == 'surface_object_lifecycle=ABSENT_IN_EMULATOR',
             f'expected separated CPU lifecycle marker, got: {stdout_lines[:1]}')
        need(args.part == 'write' or stdout_lines[1:] == expected_obs,
             f'surf3D observations mismatch: expected {expected_obs}, got {stdout_lines[1:]}')
        if args.part == 'read':
            print(f'{config}: read part: {len(expected_obs)} surface read observation lines equal to GB10 job 709')
            return

        actual_bytes = snap_out.read_bytes()
        need(actual_bytes == expected_bytes,
             f'snapshot bytes mismatch: expected sha256={expected_digest}, '
             f'got sha256={hashlib.sha256(actual_bytes).hexdigest()}')

        # Wrong-slice-stride control
        wrong_out = work / 'wrong_stride.bin'
        wrong_lines = sp.check_output(
            [str(exe), str(wrong_out), '--wrong-slice-stride'], text=True, timeout=30).splitlines()
        need(wrong_lines[0] == 'surface_object_lifecycle=ABSENT_IN_EMULATOR',
             'wrong-slice-stride run missing separated lifecycle marker')
        wrong_bytes = wrong_out.read_bytes()
        need(wrong_bytes[:SNAP_BYTES] == expected_bytes[:SNAP_BYTES], 'wrong-stride initial mismatch')
        diffs = diff_post_level0(wrong_bytes[SNAP_BYTES:], expected_bytes[SNAP_BYTES:])
        need(diffs == expected_wrong,
             f'wrong-slice-stride control mismatch: expected {expected_wrong}, got {diffs}')

        # Trap boundary checks
        for flag in ('--trap-z-under', '--trap-z-over'):
            trapped = sp.run([str(exe), str(work / 'unused.bin'), flag],
                             capture_output=True, text=True, timeout=30)
            need(trapped.returncode != 0 and 'surface boundary trap' in trapped.stderr,
                 f'{flag} did not trap cleanly: rc={trapped.returncode}\n{trapped.stderr}')

        print(f'{config}: 576/576 GB10 job 709 snapshot bytes (2x288 B) match '
              f'(SHA-256 {expected_digest[:16]}); wrong-slice-stride control rejected (2/2 diffs); '
              f'Trap z=-1/z=4 caught; {gb10_status_count}/21 GB10 API/refusal records separated from CPU staged I/O')


if __name__ == '__main__':
    main()
