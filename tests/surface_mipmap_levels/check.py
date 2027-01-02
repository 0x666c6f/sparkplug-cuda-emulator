# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 job 590 two-level mipmap surface snapshots with the installed package."""
import argparse
import base64
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess as sp
import tempfile


L0_W, L0_H = 8, 6
L1_W, L1_H = 4, 3
L0_N = L0_W * L0_H  # 48
L1_N = L1_W * L1_H  # 12
SNAP_WORDS = L0_N + L1_N  # 60
WRITE_X, WRITE_Y = 1, 1
WRITES = (0xDEADBEEF, 0x7FC01234)


def need(ok, message):
    if not ok:
        raise SystemExit(message)


def initial_words(level_idx, count):
    base = 0x11000000 * (level_idx + 1)
    return [base + i for i in range(count)]


def verify_gb10_lifecycle_record(status_text):
    """Validate retained GB10 public surface-object lifecycle statuses separately from CPU I/O."""
    lines = [line.strip() for line in status_text.splitlines() if line.strip() and not line.startswith('#')]
    expected_lifecycle = [
        'cudaCreateSurfaceObject[step=0,level=0] status=0 (cudaSuccess) handle_non_zero=1',
        'cudaGetSurfaceObjectResourceDesc[step=0,level=0] status=0 (cudaSuccess) resType=0 array_match=1',
        'cudaDestroySurfaceObject[step=0,level=0] status=0 (cudaSuccess)',
        'cudaCreateSurfaceObject[step=1,level=1] status=0 (cudaSuccess) handle_non_zero=1',
        'cudaGetSurfaceObjectResourceDesc[step=1,level=1] status=0 (cudaSuccess) resType=0 array_match=1',
        'cudaDestroySurfaceObject[step=1,level=1] status=0 (cudaSuccess)',
    ]
    for entry in expected_lifecycle:
        need(entry in lines, f'missing GB10 job 590 lifecycle status record: {entry}')
    api_lines = [line for line in lines if 'status=' in line]
    need(len(api_lines) == 26, f'expected 26 GB10 API status lines, got {len(api_lines)}')
    need(all('status=0 (cudaSuccess)' in line for line in api_lines),
         'unexpected non-zero status in GB10 job 590 status record')
    return len(api_lines)


def verify_independent_invariants(raw_bytes):
    need(len(raw_bytes) == 2 * SNAP_WORDS * 4,
         f'expected {2 * SNAP_WORDS * 4} snapshot bytes, got {len(raw_bytes)}')
    words = list(struct.unpack(f'<{2 * SNAP_WORDS}I', raw_bytes))
    s0, s1 = words[:SNAP_WORDS], words[SNAP_WORDS:]
    l0_init = initial_words(0, L0_N)
    l1_init = initial_words(1, L1_N)
    l0_idx = WRITE_Y * L0_W + WRITE_X
    l1_idx = WRITE_Y * L1_W + WRITE_X

    exp0_l0 = list(l0_init)
    exp0_l0[l0_idx] = WRITES[0]
    exp1_l1 = list(l1_init)
    exp1_l1[l1_idx] = WRITES[1]

    need(s0[:L0_N] == exp0_l0, 'step 0 level 0 write/preservation mismatch')
    need(s0[L0_N:] == l1_init, 'step 0 neighboring level 1 was modified')
    need(s1[:L0_N] == exp0_l0, 'step 1 neighboring level 0 was modified')
    need(s1[L0_N:] == exp1_l1, 'step 1 level 1 write/preservation mismatch')


def diff_snapshot0(actual_bytes, expected_bytes):
    actual = struct.unpack(f'<{SNAP_WORDS}I', actual_bytes)
    expected = struct.unpack(f'<{SNAP_WORDS}I', expected_bytes[:SNAP_WORDS * 4])
    diffs = []
    for cell in range(L0_N):
        if actual[cell] != expected[cell]:
            diffs.append(f'level 0 cell ({cell % L0_W},{cell // L0_W}): '
                         f'expected {expected[cell]:08x}, got {actual[cell]:08x}')
    for cell in range(L1_N):
        if actual[L0_N + cell] != expected[L0_N + cell]:
            diffs.append(f'level 1 cell ({cell % L1_W},{cell // L1_W}): '
                         f'expected {expected[L0_N + cell]:08x}, got {actual[L0_N + cell]:08x}')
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
    expected_bytes = base64.b64decode((captures / 'job590_snapshots.bin.b64').read_bytes())
    expected_digest = (captures / 'job590_snapshots.sha256').read_text().strip()
    expected_obs = (captures / 'job590_observed.txt').read_text().strip().splitlines()
    expected_wrong = (captures / 'job590_wrong_level.txt').read_text().strip().splitlines()[1:]

    need(len(expected_bytes) == 480 and hashlib.sha256(expected_bytes).hexdigest() == expected_digest,
         'job 590 snapshot golden digest mismatch')
    gb10_status_count = verify_gb10_lifecycle_record((captures / 'job590_api_statuses.txt').read_text())

    with tempfile.TemporaryDirectory(prefix='surface-mipmap-levels-') as tmp:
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

        exe = args.exe.resolve() if args.exe else consumer_build / 'surface_mipmap_levels_consumer'
        snap_out = work / 'cpu_snapshots.bin'
        stdout_lines = sp.check_output([str(exe), str(snap_out)], text=True, timeout=30).splitlines()
        need(stdout_lines[0] == 'surface_object_lifecycle=ABSENT_IN_EMULATOR',
             f'expected separated CPU lifecycle marker, got: {stdout_lines[:1]}')
        need(args.part == 'write' or stdout_lines[1:] == expected_obs,
             f'surf2Dread observations mismatch: expected {expected_obs}, got {stdout_lines[1:]}')
        if args.part == 'read':
            print(f'{config}: read part: {len(expected_obs)} surface read observation lines equal to GB10 job 590')
            return

        actual_bytes = snap_out.read_bytes()
        need(actual_bytes == expected_bytes,
             f'snapshot bytes mismatch: expected sha256={expected_digest}, '
             f'got sha256={hashlib.sha256(actual_bytes).hexdigest()}')
        verify_independent_invariants(actual_bytes)

        wrong_out = work / 'wrong_snapshot.bin'
        wrong_lines = sp.check_output(
            [str(exe), str(wrong_out), '--wrong-level'], text=True, timeout=30).splitlines()
        need(wrong_lines[0] == 'surface_object_lifecycle=ABSENT_IN_EMULATOR',
             'wrong-level run missing separated lifecycle marker')
        wrong_diffs = diff_snapshot0(wrong_out.read_bytes(), expected_bytes)
        need(wrong_diffs == expected_wrong,
             f'wrong-level control mismatch: expected {expected_wrong}, got {wrong_diffs}')

        print(f'{config}: 480/480 GB10 job 590 snapshot bytes match '
              f'(SHA-256 {expected_digest[:16]}); wrong-level control caught 2/2 diffs; '
              f'{gb10_status_count}/26 GB10 lifecycle statuses recorded separately from CPU staged I/O')


if __name__ == '__main__':
    main()
