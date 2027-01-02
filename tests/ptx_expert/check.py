# SPDX-License-Identifier: Apache-2.0
"""Replay the original K08 batch MXFP4 expert kernel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLD = json.loads((HERE / 'gold.json').read_text())
SHUFFLE_SOURCE = 'const uint32_t b0[2] = {x.x, x.y};'
SHUFFLE_FAULT = 'const uint32_t b0[2] = {x.y, x.x};'


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def digest(path):
    return {'size': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def build(work, args, cache, fault=False):
    mode = ['-DSPK_L2HINT_K06=2' if cache else '-DSPK_L2HINT_K06=0']
    flags = [
        args.compiler, '-std=c++17', '-O' + args.optimization,
        '-fno-extern-tls-init', '-U_FORTIFY_SOURCE', '-ffp-contract=off',
        '-ffunction-sections', '-fdata-sections', '-fno-strict-aliasing',
        '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include',
        '-I', args.fixture / 'kernels', '-I', args.fixture / 'include',
    ]
    raw = work / 'preprocessed.ii'
    lowered = work / 'lowered.ii'
    exe = work / ('fault' if fault else 'run')
    subprocess.run([
        *flags, *mode, '-D__CUDA_ARCH__=1210', '-D__CUDA_ARCH_SPECIFIC__=1210',
        '-DCUDA_EMULATOR_TRANSLATE_PTX', '-include', 'nvcc.h',
        '-x', 'c++', '-E', '-P', HERE / 'expert.cu', '-o', raw,
    ], check=True, timeout=100)
    if fault:
        source = raw.read_text()
        require(source.count(SHUFFLE_SOURCE) == 1, 'fixture changed around the A/B fragment')
        raw.write_text(source.replace(SHUFFLE_SOURCE, SHUFFLE_FAULT))
    subprocess.run([
        sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', raw,
        '--strict', '--report', work / 'ptx.json', '-o', lowered,
    ], check=True, timeout=60)
    ptx = json.loads((work / 'ptx.json').read_text())
    require(not ptx['refused'], 'translator refused an instruction')
    names = ptx['lowered']
    require(names.get('mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32'), 'MMA not replayed')
    if cache:
        require(any('ld.global' in name and 'cache_hint' in name for name in names),
                'cache mode did not reach a load with a policy operand')
    subprocess.run([
        *flags, lowered, '-Wl,--gc-sections', args.library, '-latomic', '-o', exe,
    ], check=True, timeout=150)
    return exe


def replay(exe, seed, order, fault=False):
    work = exe.parent / ('fault-run' if fault else f'{seed}-{order}')
    work.mkdir()
    flags = ['--holdout'] if seed == 'holdout' else []
    subprocess.run([exe, *flags], check=True, cwd=work, timeout=140,
                   env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order})
    expected = GOLD['cases'][seed]
    require(digest(work / 'expert.in') == expected['expert.in'], f'{seed} input mismatch')
    result = digest(work / 'expert.out')
    if fault:
        require(result['size'] == expected['expert.out']['size'], 'fault changed the output format')
        require(result != expected['expert.out'], 'swapped MMA input lanes went undetected')
    else:
        require(result == expected['expert.out'],
                f'{exe.parent.name} {seed} {order} output mismatch. Got {result}')
    print(f'{exe.parent.name} {seed} {order} {result["sha256"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('compiler')
    parser.add_argument('library', type=Path)
    parser.add_argument('optimization')
    parser.add_argument('fixture', type=Path)
    parser.add_argument('--mode', choices=('normal', 'cache'))
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    for relative, expected in GOLD['fixture'].items():
        path = args.fixture / relative
        require(path.is_file() and digest(path)['sha256'] == expected,
                f'pinned production source differs at {relative}')
    with tempfile.TemporaryDirectory(prefix='ptx-expert-') as name:
        work = Path(name)
        labels = (args.mode,) if args.mode else ('normal', 'cache')
        for label in labels:
            folder = work / label
            folder.mkdir()
            exe = build(folder, args, cache=(label == 'cache'))
            for seed in GOLD['cases']:
                for order in ('ascending', 'descending', 'seeded:3'):
                    replay(exe, seed, order)
        if 'normal' in labels:
            folder = work / 'swapped'
            folder.mkdir()
            exe = build(folder, args, cache=False, fault=True)
            replay(exe, 'standard', 'ascending', fault=True)
            print('K08 batch expert detected the swapped-lane control', flush=True)
    print(f'K08 batch expert passed {6 * len(labels)} exact replays', flush=True)


if __name__ == '__main__':
    main()
