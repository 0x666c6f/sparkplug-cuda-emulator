# SPDX-License-Identifier: Apache-2.0
"""The 704 memory-ordered ld/st vectors of 32- and 64-bit elements (forms.py) against a GB10 and a rule, and faults that each must be caught.
README.md says what each part holds.

check.py replay|faults CXX LIBRARY OPT
check.py digests FORMS     writes gb10.txt from what a GB10 printed"""
import hashlib, os, resource, shutil, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE)]
import forms  # noqa: E402
LANES, SLOT, M = 32, 32, (1 << 64) - 1
ORDERS = [('legacy', 'ascending'), ('descending', 'descending'), ('interleaved:3', 'seeded:7')]   # (warps, blocks)
EDGE = (0x7FF0000000000001, 0x8000000000000000, M, 0x7F8000017FC00001)
FAULTS = {   # (file, old, new, which forms must miss)
    'no vectors in the translator': ('tools/inline_ptx.py', 'MEM_ORDER_VEC = mem_order_vector_forms()\n', 'MEM_ORDER_VEC = {}\n', 'refused'),
    'elements of a load in the wrong order': ('emu/ptx_mem_order.h', '    __atomic_load(ptr + i, &bits_val, static_cast<int>(Ord));\n    out.v[i]',
                                              '    __atomic_load(ptr + (i ^ 1u), &bits_val, static_cast<int>(Ord));\n    out.v[i]', 'loads'),
    'a store one element short': ('emu/ptx_mem_order.h', '  for (unsigned i = 0; i < N; ++i) {\n    Raw bits_val = ::emu::bits<Raw>(values[i]);',
                                  '  for (unsigned i = 0; i + 1 < N; ++i) {\n    Raw bits_val = ::emu::bits<Raw>(values[i]);', 'stores'),
}


def byte(f, t, j):
    if t % 8 < 4: return EDGE[(t + j // 8) % 4] >> (8 * (j % 8)) & 0xFF
    x = ((f * 32 + t) * 32 + j + 1) * 0x9E3779B97F4A7C15 & M; x ^= x >> 29
    return x >> 56 & 0xFF


def rule():
    """Each lane sees the vector's bytes of its slot, whole and in their order, and the guard behind them: a load gives them, a store writes them."""
    out = bytearray()
    for f, (op, load, sp, n, k, c, w) in enumerate(forms.forms()):
        for t in range(LANES):
            out += bytes(byte(f, t, j) for j in range(n * w)) + b'\xA5' * (SLOT - n * w)
    return bytes(out)


def digests(b):
    return {op: hashlib.sha256(b[i * LANES * SLOT:(i + 1) * LANES * SLOT]).hexdigest() for i, (op, *_) in enumerate(forms.forms())}


def build(work, root):
    cxx, library, opt = sys.argv[2:5]
    work.mkdir(parents=True)
    subprocess.run([sys.executable, '-IB', HERE / 'forms.py', work / 'cases.inc'], check=True)
    flags = ['-std=c++17', '-w', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', f'-I{root / "emu"}', f'-I{root / "emu/include"}', f'-I{work}', '-include', 'nvcc.h']
    subprocess.run([cxx, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / 'replay.cu', '-o', work / 'in.ii'], check=True)
    t = subprocess.run([sys.executable, '-IB', root / 'tools/inline_ptx.py', work / 'in.ii', '-o', work / 'out.ii', '--strict'], capture_output=True, text=True)
    if t.returncode: return None, t.stdout + t.stderr
    subprocess.run([cxx, *flags, f'-O{opt}', '-c', work / 'out.ii', '-o', work / 'one.o'], check=True)
    names = subprocess.run([sys.executable, '-IB', root / 'tools/shared_memory.py', work / 'one.o'], capture_output=True, text=True, check=True).stdout.split()
    subprocess.run([cxx, '-pthread', work / 'one.o', *names, Path(library).resolve(), '-o', work / 'replay'], check=True)
    return work / 'replay', ''


def run(program, work, warps='legacy', blocks='ascending'):
    env = {**os.environ, 'CUDA_EMU_WARP_ORDER': warps, 'CUDA_EMU_BLOCK_ORDER': blocks}
    subprocess.run([program, 'forms', work / 'forms.bin'], check=True, env=env, timeout=600)
    return (work / 'forms.bin').read_bytes()


def main(work):
    mode = sys.argv[1]
    if mode == 'digests':
        b = Path(sys.argv[2]).read_bytes()
        assert b == rule(), 'the GB10 is not the rule'
        (HERE / 'gb10.txt').write_text('# GB10, CUDA 13.5 (V13.5.79), sm_121a, driver 580.196.07, gpuq gate job ' + sys.argv[3] + ', three equal runs: SHA-256 of the 32 lanes of each form\n'
                                       + ''.join(f'{k} {v}\n' for k, v in digests(b).items()))
        return
    gb10 = dict(l.split() for l in (HERE / 'gb10.txt').read_text().splitlines() if not l.startswith('#'))
    assert gb10 == digests(rule()), 'gb10.txt is not the rule'
    if mode == 'replay':
        program, why = build(work / 'plain', ROOT); assert program, why
        for warps, blocks in ORDERS:
            got = digests(run(program, work, warps, blocks))
            wrong = [k for k in gb10 if got[k] != gb10[k]]
            assert not wrong, (warps, blocks, wrong[:5])
        print(f'{len(gb10)} memory-ordered vectors of 32- and 64-bit elements, 32 lanes each, in {len(ORDERS)} orders: the bytes of the GB10')
    elif mode == 'faults':
        for n, (name, (file, old, new, what)) in enumerate(FAULTS.items()):
            root = work / f'f{n}'
            for part in ('emu', 'tools'): shutil.copytree(ROOT / part, root / part)
            text = (root / file).read_text(); assert text.count(old) == 1, (name, text.count(old)); (root / file).write_text(text.replace(old, new))
            program, why = build(root / 'build', root)
            if what == 'refused':
                assert program is None and '.v' in why, (name, why[-200:])
                print(f'{name}: the program is refused'); continue
            got = digests(run(program, root))
            missed = {k for k in gb10 if got[k] != gb10[k]}
            want = {op for op, load, *_ in forms.forms() if load == (what == 'loads')}
            assert missed == want, (name, len(missed), len(want))
            print(f'{name}: the {len(want)} {what} are not the GB10, all others are')
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
