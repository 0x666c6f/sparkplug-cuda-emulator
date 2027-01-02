# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 job 756 Level-1 uint4 layered cubemap snapshots with the installed package."""
import argparse
import base64
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess as sp
import tempfile


SNAP_BYTES = 240 * 16  # 3840 bytes = 960 uint32_t lane words


def need(ok, message):
    if not ok:
        raise SystemExit(message)


def verify_gb10_api_records(status_text):
    lines = [line.strip() for line in status_text.splitlines() if line.strip() and not line.startswith('#')]
    required = [
        'cudaArrayGetInfo[level=0] status=0 (cudaSuccess) extent=4x4x12 channel=(32,32,32,32,kind=1) flags=0x7',
        'cudaArrayGetInfo[level=1] status=0 (cudaSuccess) extent=2x2x12 channel=(32,32,32,32,kind=1) flags=0x7',
        'cudaCreateSurfaceObject[level=1] status=0 (cudaSuccess) handle_non_zero=1',
        'cudaGetSurfaceObjectResourceDesc[level=1] status=0 (cudaSuccess) resType=0 array_match=1',
        'cudaDestroySurfaceObject[level=1] status=0 (cudaSuccess)',
    ]
    for entry in required:
        need(entry in lines, f'missing GB10 job 756 API record: {entry}')
    api_lines = [line for line in lines if 'status=' in line]
    need(len(api_lines) == 18, f'expected 18 GB10 API status lines, got {len(api_lines)}')
    need(all('status=0 (cudaSuccess)' in line for line in api_lines),
         'unexpected non-zero status in GB10 job 756 status record')
    return len(api_lines)


def diff_post_snapshot(actual_post, expected_post):
    actual = struct.unpack('<960I', actual_post)
    expected = struct.unpack('<960I', expected_post)
    diffs = []
    # Level 0: 192 texels (4x4x12), Level 1: 48 texels (2x2x12)
    for lv, side, base_texel in ((0, 4, 0), (1, 2, 192)):
        for cube in range(2):
            for face in range(6):
                lf = cube * 6 + face
                for cell in range(side * side):
                    t = base_texel + lf * (side * side) + cell
                    a = actual[4 * t:4 * t + 4]
                    e = expected[4 * t:4 * t + 4]
                    if a != e:
                        diffs.append(
                            f'level {lv} lf {lf} (cube {cube} face {face}) cell ({cell % side},{cell // side}): '
                            f'expected ({e[0]:08x},{e[1]:08x},{e[2]:08x},{e[3]:08x}), '
                            f'got ({a[0]:08x},{a[1]:08x},{a[2]:08x},{a[3]:08x})'
                        )
    return diffs


def parse_control_diffs(ctrl_text, label):
    prefix = f'[{label}] '
    return [line[len(prefix):] for line in ctrl_text.splitlines() if line.startswith(prefix)]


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
    expected_bytes = base64.b64decode((captures / 'job756_snapshots.bin.b64').read_bytes())
    expected_digest = (captures / 'job756_snapshots.sha256').read_text().strip()
    expected_obs = (captures / 'job756_observed.txt').read_text().strip().splitlines()
    ctrl_text = (captures / 'job756_controls.txt').read_text()
    expected_wrong_layer = parse_control_diffs(ctrl_text, 'wrong-layer')
    expected_wrong_level = parse_control_diffs(ctrl_text, 'wrong-level')

    need(len(expected_bytes) == 7680 and hashlib.sha256(expected_bytes).hexdigest() == expected_digest,
         'job 756 snapshot golden digest mismatch')
    need(len(expected_wrong_layer) == 2 and len(expected_wrong_level) == 2,
         'unexpected job 756 control manifest')
    gb10_status_count = verify_gb10_api_records((captures / 'job756_api_statuses.txt').read_text())

    with tempfile.TemporaryDirectory(prefix='surface-mipmap-cubemap-l1-vec4-') as tmp:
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

        exe = args.exe.resolve() if args.exe else consumer_build / 'surface_mipmap_cubemap_layered_l1_vec4_consumer'
        snap_out = work / 'cpu_snapshots.bin'
        stdout_lines = sp.check_output([str(exe), str(snap_out)], text=True, timeout=30).splitlines()
        need(stdout_lines[0] == 'surface_object_lifecycle=ABSENT_IN_EMULATOR',
             f'expected separated CPU lifecycle marker, got: {stdout_lines[:1]}')
        need(args.part == 'write' or stdout_lines[1:] == expected_obs,
             f'uint4 observations mismatch: expected {expected_obs}, got {stdout_lines[1:]}')
        if args.part == 'read':
            print(f'{config}: read part: {len(expected_obs)} surface read observation lines equal to GB10 job 756')
            return

        actual_bytes = snap_out.read_bytes()
        need(actual_bytes == expected_bytes,
             f'snapshot bytes mismatch: expected sha256={expected_digest}, '
             f'got sha256={hashlib.sha256(actual_bytes).hexdigest()}')

        # Verify adjacent-layer guards lf=9 and lf=11 on Level 1 explicitly
        l1_base = 192 * 16
        for guard_lf in (9, 11):
            start = l1_base + guard_lf * 4 * 16
            end = start + 4 * 16
            need(actual_bytes[SNAP_BYTES + start:SNAP_BYTES + end] == actual_bytes[start:end],
                 f'adjacent-layer guard lf={guard_lf} was modified')

        for flag, label, expected_diffs in (
            ('--wrong-layer', 'wrong-layer', expected_wrong_layer),
            ('--wrong-level', 'wrong-level', expected_wrong_level),
        ):
            ctrl_out = work / f'{label}.bin'
            ctrl_lines = sp.check_output([str(exe), str(ctrl_out), flag], text=True, timeout=30).splitlines()
            need(ctrl_lines[0] == 'surface_object_lifecycle=ABSENT_IN_EMULATOR',
                 f'{label} run missing separated lifecycle marker')
            ctrl_bytes = ctrl_out.read_bytes()
            need(ctrl_bytes[:SNAP_BYTES] == expected_bytes[:SNAP_BYTES], f'{label} initial mismatch')
            diffs = diff_post_snapshot(ctrl_bytes[SNAP_BYTES:], expected_bytes[SNAP_BYTES:])
            need(diffs == expected_diffs,
                 f'{label} control mismatch: expected {expected_diffs}, got {diffs}')

        print(f'{config}: 7,680/7,680 GB10 job 756 bytes (2x3,840 B) and adjacent guards lf=9/lf=11 match '
              f'(SHA-256 {expected_digest[:16]}); wrong-layer and wrong-level controls rejected (4/4 diffs); '
              f'{gb10_status_count}/18 GB10 API/resource statuses separated from CPU staged I/O')


if __name__ == '__main__':
    main()
