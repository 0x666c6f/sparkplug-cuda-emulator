# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 job 622 layered mipmap surface snapshots with the installed package."""
import argparse
import base64
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess as sp
import tempfile


L0_W, L0_H, LAYERS = 8, 6, 3
L1_W, L1_H = 4, 3
L0_N = L0_W * L0_H * LAYERS  # 144
L1_N = L1_W * L1_H * LAYERS  # 36
SNAP_WORDS = L0_N + L1_N  # 180


def need(ok, message):
    if not ok:
        raise SystemExit(message)


def sentinel(lv, layer, cell):
    return 0x10000000 * (lv + 1) + 0x00100000 * (layer + 1) + cell


def initial_level(lv, w, h):
    return [sentinel(lv, layer, cell) for layer in range(LAYERS) for cell in range(w * h)]


def verify_gb10_resource_and_api_records(status_text):
    """Validate retained GB10 public resource/API statuses separately from CPU staged I/O."""
    lines = [line.strip() for line in status_text.splitlines() if line.strip() and not line.startswith('#')]
    required = [
        'cudaArrayGetInfo[level=0] status=0 (cudaSuccess) extent=8x6x3 channel=(32,0,0,0,kind=1) flags=0x3',
        'cudaArrayGetInfo[level=1] status=0 (cudaSuccess) extent=4x3x3 channel=(32,0,0,0,kind=1) flags=0x3',
        'cudaCreateSurfaceObject[step=0,level=0] status=0 (cudaSuccess) handle_non_zero=1',
        'cudaGetSurfaceObjectResourceDesc[step=0,level=0] status=0 (cudaSuccess) resType=0 array_match=1',
        'cudaDestroySurfaceObject[step=0,level=0] status=0 (cudaSuccess)',
        'cudaCreateSurfaceObject[step=1,level=1] status=0 (cudaSuccess) handle_non_zero=1',
        'cudaGetSurfaceObjectResourceDesc[step=1,level=1] status=0 (cudaSuccess) resType=0 array_match=1',
        'cudaDestroySurfaceObject[step=1,level=1] status=0 (cudaSuccess)',
    ]
    for entry in required:
        need(entry in lines, f'missing GB10 job 622 resource/API record: {entry}')
    api_lines = [line for line in lines if 'status=' in line]
    need(len(api_lines) == 26, f'expected 26 GB10 API status lines, got {len(api_lines)}')
    need(all('status=0 (cudaSuccess)' in line for line in api_lines),
         'unexpected non-zero status in GB10 job 622 status record')
    return len(api_lines)


def verify_independent_invariants(raw_bytes):
    need(len(raw_bytes) == 2 * SNAP_WORDS * 4,
         f'expected {2 * SNAP_WORDS * 4} snapshot bytes, got {len(raw_bytes)}')
    words = list(struct.unpack(f'<{2 * SNAP_WORDS}I', raw_bytes))
    s0, s1 = words[:SNAP_WORDS], words[SNAP_WORDS:]
    exp0_l0 = initial_level(0, L0_W, L0_H)
    exp0_l1 = initial_level(1, L1_W, L1_H)
    exp0_l0[1 * (L0_W * L0_H) + 1 * L0_W + 2] = 0xDEADBEEF
    exp1_l1 = list(exp0_l1)
    exp1_l1[2 * (L1_W * L1_H) + 1 * L1_W + 1] = 0x7FC01234

    need(s0[:L0_N] == exp0_l0, 'step 0 level 0 write/preservation mismatch')
    need(s0[L0_N:] == exp0_l1, 'step 0 neighboring level 1 was modified')
    need(s1[:L0_N] == exp0_l0, 'step 1 neighboring level 0 was modified')
    need(s1[L0_N:] == exp1_l1, 'step 1 level 1 write/preservation mismatch')


def diff_snapshot0(actual_bytes, expected_bytes):
    actual = struct.unpack(f'<{SNAP_WORDS}I', actual_bytes)
    expected = struct.unpack(f'<{SNAP_WORDS}I', expected_bytes[:SNAP_WORDS * 4])
    diffs = []
    for layer in range(LAYERS):
        for cell in range(L0_W * L0_H):
            idx = layer * (L0_W * L0_H) + cell
            if actual[idx] != expected[idx]:
                diffs.append(f'level 0 layer {layer} cell ({cell % L0_W},{cell // L0_W}): '
                             f'expected {expected[idx]:08x}, got {actual[idx]:08x}')
    for layer in range(LAYERS):
        for cell in range(L1_W * L1_H):
            idx = L0_N + layer * (L1_W * L1_H) + cell
            if actual[idx] != expected[idx]:
                diffs.append(f'level 1 layer {layer} cell ({cell % L1_W},{cell // L1_W}): '
                             f'expected {expected[idx]:08x}, got {actual[idx]:08x}')
    return diffs


def parse_control_diffs(ctrl_text, label):
    prefix = f'[{label}] '
    return [line[len(prefix):] for line in ctrl_text.splitlines()
            if line.startswith(prefix) and 'expected ' in line]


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
    expected_bytes = base64.b64decode((captures / 'job622_snapshots.bin.b64').read_bytes())
    expected_digest = (captures / 'job622_snapshots.sha256').read_text().strip()
    expected_obs = (captures / 'job622_observed.txt').read_text().strip().splitlines()
    ctrl_text = (captures / 'job622_controls.txt').read_text()
    expected_wrong_layer = parse_control_diffs(ctrl_text, 'wrong-layer')
    expected_wrong_level = parse_control_diffs(ctrl_text, 'wrong-level')

    need(len(expected_bytes) == 1440 and hashlib.sha256(expected_bytes).hexdigest() == expected_digest,
         'job 622 snapshot golden digest mismatch')
    need(len(expected_wrong_layer) == 2 and len(expected_wrong_level) == 2,
         'unexpected job 622 control diff manifest')
    gb10_status_count = verify_gb10_resource_and_api_records(
        (captures / 'job622_api_statuses.txt').read_text())

    with tempfile.TemporaryDirectory(prefix='surface-mipmap-layered-') as tmp:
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

        exe = args.exe.resolve() if args.exe else consumer_build / 'surface_mipmap_layered_consumer'
        snap_out = work / 'cpu_snapshots.bin'
        stdout_lines = sp.check_output([str(exe), str(snap_out)], text=True, timeout=30).splitlines()
        need(stdout_lines[0] == 'surface_object_lifecycle=ABSENT_IN_EMULATOR',
             f'expected separated CPU lifecycle marker, got: {stdout_lines[:1]}')
        need(args.part == 'write' or stdout_lines[1:] == expected_obs,
             f'surf2DLayeredread observations mismatch: expected {expected_obs}, got {stdout_lines[1:]}')
        if args.part == 'read':
            print(f'{config}: read part: {len(expected_obs)} surface read observation lines equal to GB10 job 622')
            return

        actual_bytes = snap_out.read_bytes()
        need(actual_bytes == expected_bytes,
             f'snapshot bytes mismatch: expected sha256={expected_digest}, '
             f'got sha256={hashlib.sha256(actual_bytes).hexdigest()}')
        verify_independent_invariants(actual_bytes)

        for flag, label, expected_diffs in (
            ('--wrong-layer', 'wrong-layer', expected_wrong_layer),
            ('--wrong-level', 'wrong-level', expected_wrong_level),
        ):
            ctrl_out = work / f'{label}.bin'
            ctrl_lines = sp.check_output([str(exe), str(ctrl_out), flag], text=True, timeout=30).splitlines()
            need(ctrl_lines[0] == 'surface_object_lifecycle=ABSENT_IN_EMULATOR',
                 f'{label} run missing separated lifecycle marker')
            diffs = diff_snapshot0(ctrl_out.read_bytes(), expected_bytes)
            need(diffs == expected_diffs,
                 f'{label} control mismatch: expected {expected_diffs}, got {diffs}')

        print(f'{config}: 1,440/1,440 GB10 job 622 snapshot bytes (2x180 words) match '
              f'(SHA-256 {expected_digest[:16]}); wrong-layer and wrong-level controls both failed as expected (4/4 diffs); '
              f'{gb10_status_count}/26 GB10 resource/API statuses recorded separately from CPU staged I/O')


if __name__ == '__main__':
    main()
