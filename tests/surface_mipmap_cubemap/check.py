# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 job 658 cubemap mipmap surface snapshots with the installed package."""
import argparse
import base64
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess as sp
import tempfile


L0_SIDE, L1_SIDE, FACES = 4, 2, 6
L0_N = L0_SIDE * L0_SIDE * FACES  # 96
L1_N = L1_SIDE * L1_SIDE * FACES  # 24
SNAP_WORDS = L0_N + L1_N  # 120


def need(ok, message):
    if not ok:
        raise SystemExit(message)


def sentinel(lv, face, cell):
    return 0x10000000 * (lv + 1) + 0x01000000 * (face + 1) + cell


def verify_gb10_resource_and_api_records(status_text):
    """Validate retained GB10 public resource/API statuses separately from CPU staged I/O."""
    lines = [line.strip() for line in status_text.splitlines() if line.strip() and not line.startswith('#')]
    required = [
        'cudaArrayGetInfo[level=0] status=0 (cudaSuccess) extent=4x4x6 channel=(32,0,0,0,kind=1) flags=0x6',
        'cudaArrayGetInfo[level=1] status=0 (cudaSuccess) extent=2x2x6 channel=(32,0,0,0,kind=1) flags=0x6',
        'cudaCreateSurfaceObject[level=0] status=0 (cudaSuccess) handle_non_zero=1',
        'cudaGetSurfaceObjectResourceDesc[level=0] status=0 (cudaSuccess) resType=0 array_match=1',
        'cudaDestroySurfaceObject[level=0] status=0 (cudaSuccess)',
    ]
    for entry in required:
        need(entry in lines, f'missing GB10 job 658 resource/API record: {entry}')
    api_lines = [line for line in lines if 'status=' in line]
    need(len(api_lines) == 20, f'expected 20 GB10 API status lines, got {len(api_lines)}')
    need(all('status=0 (cudaSuccess)' in line for line in api_lines),
         'unexpected non-zero status in GB10 job 658 status record')
    return len(api_lines)


def verify_independent_invariants(raw_bytes):
    need(len(raw_bytes) == 2 * SNAP_WORDS * 4,
         f'expected {2 * SNAP_WORDS * 4} snapshot bytes, got {len(raw_bytes)}')
    words = list(struct.unpack(f'<{2 * SNAP_WORDS}I', raw_bytes))
    init_w, post_w = words[:SNAP_WORDS], words[SNAP_WORDS:]
    exp_init = (
        [sentinel(0, f, c) for f in range(FACES) for c in range(L0_SIDE * L0_SIDE)]
        + [sentinel(1, f, c) for f in range(FACES) for c in range(L1_SIDE * L1_SIDE)]
    )
    need(init_w == exp_init, 'initial 120-word cubemap snapshot mismatch')
    exp_post = list(exp_init)
    exp_post[3 * (L0_SIDE * L0_SIDE) + 1 * L0_SIDE + 2] = 0xDEADBEEF
    need(post_w == exp_post, 'post-write 120-word cubemap snapshot mismatch')


def diff_post_snapshot(actual_post, expected_post):
    actual = struct.unpack(f'<{SNAP_WORDS}I', actual_post)
    expected = struct.unpack(f'<{SNAP_WORDS}I', expected_post)
    diffs = []
    for face in range(FACES):
        for cell in range(L0_SIDE * L0_SIDE):
            idx = face * (L0_SIDE * L0_SIDE) + cell
            if actual[idx] != expected[idx]:
                diffs.append(f'level 0 face {face} cell ({cell % L0_SIDE},{cell // L0_SIDE}): '
                             f'expected {expected[idx]:08x}, got {actual[idx]:08x}')
    for face in range(FACES):
        for cell in range(L1_SIDE * L1_SIDE):
            idx = L0_N + face * (L1_SIDE * L1_SIDE) + cell
            if actual[idx] != expected[idx]:
                diffs.append(f'level 1 face {face} cell ({cell % L1_SIDE},{cell // L1_SIDE}): '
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
    expected_bytes = base64.b64decode((captures / 'job658_snapshots.bin.b64').read_bytes())
    expected_digest = (captures / 'job658_snapshots.sha256').read_text().strip()
    expected_obs = (captures / 'job658_observed.txt').read_text().strip().splitlines()
    expected_swapped = (captures / 'job658_swapped_face.txt').read_text().strip().splitlines()[1:]

    need(len(expected_bytes) == 960 and hashlib.sha256(expected_bytes).hexdigest() == expected_digest,
         'job 658 snapshot golden digest mismatch')
    need(len(expected_swapped) == 2, 'unexpected job 658 swapped-face control manifest')
    gb10_status_count = verify_gb10_resource_and_api_records(
        (captures / 'job658_api_statuses.txt').read_text())

    with tempfile.TemporaryDirectory(prefix='surface-mipmap-cubemap-') as tmp:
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

        exe = args.exe.resolve() if args.exe else consumer_build / 'surface_mipmap_cubemap_consumer'
        snap_out = work / 'cpu_snapshots.bin'
        stdout_lines = sp.check_output([str(exe), str(snap_out)], text=True, timeout=30).splitlines()
        need(stdout_lines[0] == 'surface_object_lifecycle=ABSENT_IN_EMULATOR',
             f'expected separated CPU lifecycle marker, got: {stdout_lines[:1]}')
        need(args.part == 'write' or stdout_lines[1:] == expected_obs,
             f'surfCubemapread observations mismatch: expected {expected_obs}, got {stdout_lines[1:]}')
        if args.part == 'read':
            print(f'{config}: read part: {len(expected_obs)} surface read observation lines equal to GB10 job 658')
            return

        actual_bytes = snap_out.read_bytes()
        need(actual_bytes == expected_bytes,
             f'snapshot bytes mismatch: expected sha256={expected_digest}, '
             f'got sha256={hashlib.sha256(actual_bytes).hexdigest()}')
        verify_independent_invariants(actual_bytes)

        swapped_out = work / 'swapped_snapshots.bin'
        swapped_lines = sp.check_output(
            [str(exe), str(swapped_out), '--swapped-face'], text=True, timeout=30).splitlines()
        need(swapped_lines[0] == 'surface_object_lifecycle=ABSENT_IN_EMULATOR',
             'swapped-face run missing separated lifecycle marker')
        swapped_bytes = swapped_out.read_bytes()
        need(swapped_bytes[:480] == expected_bytes[:480], 'swapped-face initial snapshot mismatch')
        diffs = diff_post_snapshot(swapped_bytes[480:], expected_bytes[480:])
        need(diffs == expected_swapped,
             f'swapped-face control mismatch: expected {expected_swapped}, got {diffs}')

        print(f'{config}: 960/960 GB10 job 658 snapshot bytes (2x120 words) match '
              f'(SHA-256 {expected_digest[:16]}); swapped-face control failed as expected (2/2 diffs); '
              f'{gb10_status_count}/20 GB10 resource/API statuses recorded separately from CPU staged I/O')


if __name__ == '__main__':
    main()
