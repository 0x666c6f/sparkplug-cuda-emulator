# SPDX-License-Identifier: Apache-2.0
"""getctarank and __cluster_map_shared_rank through CUDA's own <cuda/ptx>, behind nvcc.h and tools/inline_ptx.py.

    check.py replay CXX OPT LIBRARY LIBCUDACXX    both.cu, unchanged, against what a GB10 wrote (gb10.json)
    check.py controls CXX OPT LIBRARY LIBCUDACXX  addresses that getctarank has to refuse, and one it takes

both.cu writes 24 words per thread and sets 21 of them: special registers, a peer's word through
__cluster_map_shared_rank, getctarank of the peer address (field 16) and of the block's own address (field 17),
elect.sync and __cluster_query_shared_rank. The 3 others keep what each side filled in: 0xDEADBEEF on the
emulator, 0xEFEFEFEF (cudaMemset) on a GB10. The comparison is of the 21 words, and has to find a changed field 17."""
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLD = json.loads((HERE / 'gb10.json').read_text())
FLAGS = ['-std=gnu++17', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-pthread', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}']
W, SET = 24, 21
MESSAGE = 'getctarank.shared::cluster.u32: invalid, unbound or unavailable address space or rank'


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=300, **more)


def build(work, name, cxx, opt, library, libcudacxx):
    raw, low, exe = work / f'{name}.ii', work / f'{name}.lowered.ii', work / name
    run(cxx, *FLAGS, '-include', 'nvcc.h', '-isystem', libcudacxx, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX',
        HERE / f'{name}.cu', '-o', raw, check=True)
    run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', raw, '-o', low, check=True)
    run(cxx, *FLAGS, '-O' + opt, '-x', 'c++', low, '-x', 'none', library, '-latomic', '-o', exe, check=True)
    return exe


def normal(data):
    words = list(struct.unpack(f'<{len(data) // 4}I', data))
    return words, hashlib.sha256(struct.pack(f'<{len(words)}I', *(0 if i % W >= SET else w for i, w in enumerate(words)))).hexdigest()


def replay(work, *tools):
    exe = build(work, 'both', *tools)
    out = work / 'emu.bin'
    done = run(exe, out, capture_output=True, text=True)
    if done.returncode:
        sys.exit(f'FAIL both.cu exit {done.returncode}\n{done.stderr}')
    data = out.read_bytes()
    if len(data) != GOLD['bytes']:
        sys.exit(f'FAIL {len(data)} bytes, not the {GOLD["bytes"]} that the GB10 wrote')
    words, digest = normal(data)
    if digest != GOLD['set_sha256']:
        sys.exit(f'FAIL the {SET} set words of each record differ from GB10 gate {GOLD["gate"]}: {digest}')
    if any(w != 0xDEADBEEF for i, w in enumerate(words) if i % W >= SET):
        sys.exit('FAIL a word that both.cu does not set changed')
    wrong = list(words)
    wrong[17] += 1  # the first thread's getctarank of its own block
    if normal(struct.pack(f'<{len(wrong)}I', *wrong))[1] == GOLD['set_sha256']:
        sys.exit('FAIL the comparison did not find a changed field 17')
    print(f'PASS: {len(words) // W} records of {SET} words equal GB10 gate {GOLD["gate"]}, getctarank of peer and own '
          'addresses included; a changed field 17 was found')


def controls(work, *tools):
    exe = build(work, 'controls', *tools)
    for mode in ('global', 'outside'):
        done = run(exe, mode, capture_output=True, text=True)
        if done.returncode == 0 or MESSAGE not in done.stderr:
            sys.exit(f'FAIL {mode} was not refused (exit {done.returncode})\n{done.stderr}')
    done = run(exe, 'inside', capture_output=True, text=True)
    if done.returncode or done.stdout != 'rank 1\nrank 1\n':
        sys.exit(f'FAIL inside (exit {done.returncode})\n{done.stdout}{done.stderr}')
    print('PASS: a global address and rank 2 of a cluster of 2 were refused; the window word of rank 1 gave 1')


def main():
    if len(sys.argv) != 6 or sys.argv[1] not in ('replay', 'controls'):
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory(prefix='cluster-ptx-getctarank-') as tmp:
        (replay if sys.argv[1] == 'replay' else controls)(Path(tmp), *sys.argv[2:])


if __name__ == '__main__':
    main()
