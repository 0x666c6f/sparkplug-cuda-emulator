# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 job 691 layered cubemap mipmap surface snapshots with the installed package."""
import argparse
import base64
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess as sp
import tempfile


L0_SIDE, L1_SIDE, CUBES, FACES = 4, 2, 2, 6
LAYER_FACES = CUBES * FACES  # 12
L0_N = L0_SIDE * L0_SIDE * LAYER_FACES  # 192
L1_N = L1_SIDE * L1_SIDE * LAYER_FACES  # 48
SNAP_WORDS = L0_N + L1_N  # 240
SNAP_BYTES = SNAP_WORDS * 4  # 960


def need(ok, message):
    if not ok:
        raise SystemExit(message)


def sentinel(lv, cube, face, cell):
    return 0x10000000 * (lv + 1) + 0x01000000 * (cube + 1) + 0x00100000 * (face + 1) + cell


def verify_gb10_resource_and_api_records(status_text):
    """Validate retained GB10 public resource/API statuses separately from CPU staged I/O."""
    lines = [line.strip() for line in status_text.splitlines() if line.strip() and not line.startswith('#')]
    required = [
        'cudaArrayGetInfo[level=0] status=0 (cudaSuccess) extent=4x4x12 channel=(32,0,0,0,kind=1) flags=0x7',
        'cudaArrayGetInfo[level=1] status=0 (cudaSuccess) extent=2x2x12 channel=(32,0,0,0,kind=1) flags=0x7',
        'cudaCreateSurfaceObject[step=0,level=0] status=0 (cudaSuccess) handle_non_zero=1',
        'cudaGetSurfaceObjectResourceDesc[step=0,level=0] status=0 (cudaSuccess) resType=0 array_match=1',
        'cudaDestroySurfaceObject[step=0,level=0] status=0 (cudaSuccess)',
        'cudaCreateSurfaceObject[step=1,level=0] status=0 (cudaSuccess) handle_non_zero=1',
        'cudaGetSurfaceObjectResourceDesc[step=1,level=0] status=0 (cudaSuccess) resType=0 array_match=1',
        'cudaDestroySurfaceObject[step=1,level=0] status=0 (cudaSuccess)',
    ]
    for entry in required:
        need(entry in lines, f'missing GB10 job 691 resource/API record: {entry}')
    api_lines = [line for line in lines if 'status=' in line]
    need(len(api_lines) == 28, f'expected 28 GB10 API status lines, got {len(api_lines)}')
    need(all('status=0 (cudaSuccess)' in line for line in api_lines),
         'unexpected non-zero status in GB10 job 691 status record')
    return len(api_lines)


def verify_independent_invariants(raw_bytes):
    need(len(raw_bytes) == 3 * SNAP_BYTES,
         f'expected {3 * SNAP_BYTES} snapshot bytes, got {len(raw_bytes)}')
    words = list(struct.unpack(f'<{3 * SNAP_WORDS}I', raw_bytes))
    s_init = words[:SNAP_WORDS]
    s_c0 = words[SNAP_WORDS:2 * SNAP_WORDS]
    s_c1 = words[2 * SNAP_WORDS:]

    exp_init = (
        [sentinel(0, c, f, cell) for c in range(CUBES) for f in range(FACES) for cell in range(L0_SIDE * L0_SIDE)]
        + [sentinel(1, c, f, cell) for c in range(CUBES) for f in range(FACES) for cell in range(L1_SIDE * L1_SIDE)]
    )
    need(s_init == exp_init, 'initial 240-word layered cubemap snapshot mismatch')

    exp_c0 = list(exp_init)
    exp_c0[(0 * FACES + 2) * (L0_SIDE * L0_SIDE) + 1 * L0_SIDE + 2] = 0xDEADBEEF
    need(s_c0 == exp_c0, 'after_cube0 240-word snapshot mismatch')

    exp_c1 = list(exp_c0)
    exp_c1[(1 * FACES + 2) * (L0_SIDE * L0_SIDE) + 1 * L0_SIDE + 2] = 0x7FC01234
    need(s_c1 == exp_c1, 'after_cube1 240-word snapshot mismatch')


def diff_final_snapshot(actual_final, expected_final):
    actual = struct.unpack(f'<{SNAP_WORDS}I', actual_final)
    expected = struct.unpack(f'<{SNAP_WORDS}I', expected_final)
    diffs = []
    for cube in range(CUBES):
        for face in range(FACES):
            lf = cube * FACES + face
            for cell in range(L0_SIDE * L0_SIDE):
                idx = lf * (L0_SIDE * L0_SIDE) + cell
                if actual[idx] != expected[idx]:
                    diffs.append(f'level 0 cube {cube} face {face} cell ({cell % L0_SIDE},{cell // L0_SIDE}): '
                                 f'expected {expected[idx]:08x}, got {actual[idx]:08x}')
    for cube in range(CUBES):
        for face in range(FACES):
            lf = cube * FACES + face
            for cell in range(L1_SIDE * L1_SIDE):
                idx = L0_N + lf * (L1_SIDE * L1_SIDE) + cell
                if actual[idx] != expected[idx]:
                    diffs.append(f'level 1 cube {cube} face {face} cell ({cell % L1_SIDE},{cell // L1_SIDE}): '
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
    expected_bytes = base64.b64decode((captures / 'job691_snapshots.bin.b64').read_bytes())
    expected_digest = (captures / 'job691_snapshots.sha256').read_text().strip()
    expected_obs = (captures / 'job691_observed.txt').read_text().strip().splitlines()
    expected_wrong = (captures / 'job691_wrong_stride.txt').read_text().strip().splitlines()[1:]

    need(len(expected_bytes) == 2880 and hashlib.sha256(expected_bytes).hexdigest() == expected_digest,
         'job 691 snapshot golden digest mismatch')
    need(len(expected_wrong) == 2, 'unexpected job 691 wrong-stride control manifest')
    gb10_status_count = verify_gb10_resource_and_api_records(
        (captures / 'job691_api_statuses.txt').read_text())

    with tempfile.TemporaryDirectory(prefix='surface-mipmap-cubemap-layered-') as tmp:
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

        exe = args.exe.resolve() if args.exe else consumer_build / 'surface_mipmap_cubemap_layered_consumer'
        snap_out = work / 'cpu_snapshots.bin'
        stdout_lines = sp.check_output([str(exe), str(snap_out)], text=True, timeout=30).splitlines()
        need(stdout_lines[0] == 'surface_object_lifecycle=ABSENT_IN_EMULATOR',
             f'expected separated CPU lifecycle marker, got: {stdout_lines[:1]}')
        need(args.part == 'write' or stdout_lines[1:] == expected_obs,
             f'surfCubemapLayeredread observations mismatch: expected {expected_obs}, got {stdout_lines[1:]}')
        if args.part == 'read':
            print(f'{config}: read part: {len(expected_obs)} surface read observation lines equal to GB10 job 691')
            return

        actual_bytes = snap_out.read_bytes()
        need(actual_bytes == expected_bytes,
             f'snapshot bytes mismatch: expected sha256={expected_digest}, '
             f'got sha256={hashlib.sha256(actual_bytes).hexdigest()}')
        verify_independent_invariants(actual_bytes)

        wrong_out = work / 'wrong_stride.bin'
        wrong_lines = sp.check_output(
            [str(exe), str(wrong_out), '--wrong-stride'], text=True, timeout=30).splitlines()
        need(wrong_lines[0] == 'surface_object_lifecycle=ABSENT_IN_EMULATOR',
             'wrong-stride run missing separated lifecycle marker')
        wrong_bytes = wrong_out.read_bytes()
        need(wrong_bytes[:2 * SNAP_BYTES] == expected_bytes[:2 * SNAP_BYTES],
             'wrong-stride initial/cube0 snapshots mismatch')
        diffs = diff_final_snapshot(wrong_bytes[2 * SNAP_BYTES:], expected_bytes[2 * SNAP_BYTES:])
        need(diffs == expected_wrong,
             f'wrong-stride control mismatch: expected {expected_wrong}, got {diffs}')

        print(f'{config}: 2,880/2,880 GB10 job 691 snapshot bytes (3x240 words) match '
              f'(SHA-256 {expected_digest[:16]}); wrong-cube-stride control rejected (2/2 diffs); '
              f'{gb10_status_count}/28 GB10 resource/API statuses recorded separately from CPU staged I/O')


if __name__ == '__main__':
    main()
