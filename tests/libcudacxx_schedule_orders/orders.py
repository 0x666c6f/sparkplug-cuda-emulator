# SPDX-License-Identifier: Apache-2.0
"""A libcu++ kernel, built once by the steps of docs/CCCL.md, run under 6 block and warp orders of the emulator.

orders.py orders FOLDER SOURCE CXX OPT LIBRARY CCCL              under every order the answers have to be those of the GB10,
                                                                 byte for byte the same, with exit status 0
orders.py control FOLDER SOURCE CXX OPT LIBRARY CCCL             ticket/: its answers have to differ between the orders, and
                                                                 to miss the GB10 under at least one of them
orders.py installed FOLDER SOURCE CXX OPT BUILD CONFIG CCCL      as orders, from the package of a build that was moved

FOLDER has check.py as for tests/libcudacxx_replay.py: `check.py --inputs IN` writes the inputs and `check.py OUT` exits with 0
only for the answers of the GB10 in gb10.txt. For the control it exits with 1 for other answers that are still tickets, and
with 2 for answers that are no tickets at all."""
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tests'))
from libcudacxx_replay import FLAGS, run  # noqa: E402

# (CUDA_EMU_BLOCK_ORDER, CUDA_EMU_WARP_ORDER); None: the variable is not set
ORDERS = [(None, None), ('ascending', 'ascending'), ('descending', 'descending'), ('seeded:5', 'seeded:7'),
          ('seeded:11', 'interleaved:3'), ('descending', 'interleaved:1')]


def build(at, folder, source, cxx, opt, emu, library, cccl):
    must = dict(check=True)
    run(cxx, *FLAGS, '-include', 'nvcc.h', '-include', 'cccl.h', f'-I{emu}', f'-I{emu / "include"}', '-isystem', cccl, '-x', 'c++', '-E', '-P',
        '-DCUDA_EMULATOR_TRANSLATE_PTX', folder / source, '-o', f'{at}.in.ii', **must)
    run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', f'{at}.in.ii', '-o', f'{at}.ii', stdout=subprocess.DEVNULL, **must)
    run(cxx, *FLAGS, f'-I{emu}', f'-I{emu / "include"}', f'-O{opt}', '-c', f'{at}.ii', '-o', f'{at}.o', **must)
    run(cxx, '-pthread', f'{at}.o', library, '-ldl', '-latomic', '-o', at, **must)
    run(sys.executable, '-IB', folder / 'check.py', '--inputs', f'{at}.in', **must)


def under(at, folder, blocks, warps):
    """The exit status, stderr, answers and check.py's status and last line of one run under one order."""
    env = {k: v for k, v in os.environ.items() if k not in ('CUDA_EMU_BLOCK_ORDER', 'CUDA_EMU_WARP_ORDER')}
    env.update({k: v for k, v in (('CUDA_EMU_BLOCK_ORDER', blocks), ('CUDA_EMU_WARP_ORDER', warps)) if v})
    out = Path(f'{at}.{blocks}.{warps}.out')
    done = subprocess.run([at, f'{at}.in', out], capture_output=True, text=True, timeout=300, env=env)
    answers = out.read_bytes() if out.exists() else b''
    check = run(sys.executable, '-IB', folder / 'check.py', out, capture_output=True, text=True) if done.returncode == 0 else None
    last = (check.stdout + check.stderr).strip().splitlines()[-1:] if check else []
    return done.returncode, done.stderr, answers, check.returncode if check else None, ' '.join(last)


def orders(at, folder, source, *rest):
    build(at, folder, source, *rest)
    results = {order: under(at, folder, *order) for order in ORDERS}
    first = results[ORDERS[0]]
    for (blocks, warps), (code, err, answers, checked, last) in results.items():
        print(f'block order {blocks}, warp order {warps}: exit {code}, {hashlib.sha256(answers).hexdigest()[:16]}, {last}')
        assert code == 0, f'{folder.name} exits with {code} under block order {blocks} and warp order {warps}\n{err[-2000:]}'
        assert checked == 0, f'{folder.name} under block order {blocks} and warp order {warps}: not the answers of the GB10'
        assert answers == first[2], f'{folder.name} under block order {blocks} and warp order {warps}: other bytes than in the default order'
    print(f'{folder.name}: the answers of the GB10 under {len(ORDERS)} block and warp orders')


def control(at, folder, source, *rest):
    build(at, folder, source, *rest)
    results = {order: under(at, folder, *order) for order in ORDERS}
    for (blocks, warps), (code, err, answers, checked, last) in results.items():
        print(f'block order {blocks}, warp order {warps}: exit {code}, {hashlib.sha256(answers).hexdigest()[:16]}, {last}')
        assert code == 0 and checked in (0, 1), f'{folder.name} under block order {blocks} and warp order {warps}: no tickets\n{err[-2000:]}'
    distinct = {r[2] for r in results.values()}
    missed = sum(r[3] == 1 for r in results.values())
    assert len(distinct) >= 2 and missed >= 1, f'the control gave {len(distinct)} answers and missed the GB10 {missed} times: the orders were not seen'
    print(f'control: {len(distinct)} different answers under {len(ORDERS)} orders, {missed} of them not those of the GB10')


def main(work):
    mode, folder, source, cxx, opt = sys.argv[1], Path(sys.argv[2]).resolve(), *sys.argv[3:6]
    if mode in ('orders', 'control'):
        library, cccl = Path(sys.argv[6]).resolve(), sys.argv[7]
        (orders if mode == 'orders' else control)(work / 'kernel', folder, source, cxx, opt, ROOT / 'emu', library, cccl)
    else:
        build_dir, config, cccl = sys.argv[6:9]
        run('cmake', '--install', build_dir, '--config', config, '--prefix', work / 'first', stdout=subprocess.DEVNULL, check=True)
        (work / 'first').rename(work / 'moved')
        found = list((work / 'moved').rglob('libcuda_emulator_sim.a'))
        assert len(found) == 1, found
        orders(work / 'kernel', folder, source, cxx, opt, work / 'moved/include/cuda-emulator', found[0], cccl)


if __name__ == '__main__':
    if sys.argv[1:2] not in (['orders'], ['control'], ['installed']) or len(sys.argv) != (9 if sys.argv[1] == 'installed' else 8):
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory() as folder:
        main(Path(folder))
