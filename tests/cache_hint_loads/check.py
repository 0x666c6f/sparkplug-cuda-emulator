# SPDX-License-Identifier: Apache-2.0
"""The five loads with a cache hint, and the copies and the cache advice of sm_80_rt.h by their _impl names, against a GB10 and a rule.

check.py replay|faults CXX LIBRARY OPT
check.py digests LOADS IMPL     writes gb10.txt from what a GB10 printed"""
import hashlib, os, resource, shutil, struct, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
SIZES = [1, 1, 1, 2, 2, 4, 4, 8, 8, 8, 8, 4, 8, 2, 4, 2, 4, 4, 8, 4, 8, 8, 16, 8, 16, 16, 16, 8, 16, 16, 4, 4]   # the 32 types of loads.cu
LOADS = ['__ldca', '__ldcg', '__ldcs', '__ldcv', '__ldlu']; LANES, CELL, COPY_CELL, FROM, GUARD = 32, 32, 48, 512, 0xA5
COPIES = [(4 << c // 3, (4 << c // 3) * (c % 3) // 2) for c in range(9)]   # (size, bytes from global memory)
IMPLS = {4: '__nv_memcpy_async_shared_global_4_impl', 8: '__nv_memcpy_async_shared_global_8_impl', 16: '__nv_memcpy_async_shared_global_16_impl'}
ORDERS = 'legacy', 'descending', 'interleaved:3'
# faults of the emulator: each has to change the answers of the names it names, and only those
LOAD_LINE = '    return *ptr;                                                                                                                                 \\'
FAULTS = {
    'every load the next element': ('cache_hints.h', LOAD_LINE, LOAD_LINE.replace('return *ptr;  ', 'return ptr[1];'), set(LOADS)),
    '__ldcs alone the next element': ('cache_hints.h', '  CUDA_EMU_LOAD(__ldcs, T)  \\', '  static inline T __ldcs(const T* ptr) { return ptr[1]; } \\', {'__ldcs'}),
    'a copy of 8 bytes with all of them': ('cuda_builtins.h', '{ emu::copy_async_filled(dst, src, 8, src_size); }', '{ emu::copy_async_filled(dst, src, 8, 8); }', {IMPLS[8]}),
    'a copy of 16 bytes without its zeros': ('cuda_builtins.h', '{ emu::copy_async_filled(dst, src, 16, src_size); }', '{ emu::copy_async_filled(dst, src, src_size ? 16 : 4, src_size ? src_size : 4); }', {IMPLS[16]}),
    'advice that moves the pointer': ('cuda_builtins.h', 'inline void* __nv_associate_access_property_impl(const void* ptr, unsigned long long) { return const_cast<void*>(ptr); }',
                                      'inline void* __nv_associate_access_property_impl(const void* ptr, unsigned long long) { return (char*)const_cast<void*>(ptr) + 1; }', {'__nv_associate_access_property_impl'}),
}


def source():
    data = bytearray(((i // 2 + 1) * 0x9E3779B97F4A7C15 & (1 << 64) - 1) >> (47 if i % 2 else 21) & 255 for i in range(FROM))
    for n, v in enumerate((0, 2**64 - 1, 0x8000800080008000, 0x8000000080000000, 1 << 63, 0x7C017C017C017C01, 0x7F817F817F817F81, 0x7F8000017F800001, 0xFF800001FF800001, 0x7FF0000000000001)):
        data[16 * (3 * n + 1):16 * (3 * n + 2)] = struct.pack('<QQ', v, v)
    return bytes(0x5A if b == GUARD else b for b in data)


def rule_loads():
    data, out = source(), bytearray()
    for size in SIZES:
        for _ in LOADS:
            for lane in range(LANES):
                cell = bytearray([GUARD] * CELL); at = lane % (16 // size) * size
                cell[8 + at:8 + at + size] = data[16 * lane + at:16 * lane + at + size]; out += cell
    return bytes(out)


def rule_impl():
    data, out = source(), bytearray()
    for size, n in COPIES:
        for lane in range(LANES):
            cell = bytearray([GUARD] * COPY_CELL); cell[16:16 + size] = data[16 * lane:16 * lane + n] + bytes(size - n); out += cell
    for lane in range(LANES):
        out += struct.pack('<II', 1, data[16 * lane + 3] | data[16 * lane + 9] << 8)
    return bytes(out)


def parts(loads, impl):
    """name -> the bytes of its answers"""
    block = LANES * CELL; p = {}
    for i, name in enumerate(LOADS):
        p[name] = b''.join(loads[(t * len(LOADS) + i) * block:][:block] for t in range(len(SIZES)))
    for size, name in IMPLS.items():
        p[name] = b''.join(impl[c * LANES * COPY_CELL:][:LANES * COPY_CELL] for c, (s, _) in enumerate(COPIES) if s == size)
    p['__nv_associate_access_property_impl'] = impl[len(COPIES) * LANES * COPY_CELL:]
    return p


def digests(loads, impl):
    return {k: hashlib.sha256(v).hexdigest() for k, v in parts(loads, impl).items()}


def build(work, emu):
    cxx, library, opt = sys.argv[2:5]
    flags = ['-std=c++17', '-w', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', f'-I{emu}', f'-I{emu / "include"}', '-include', 'nvcc.h', '-DCUDA_EMU_ENABLE_MEMCPY_ASYNC']
    work.mkdir(parents=True)
    subprocess.run([cxx, *flags, f'-O{opt}', '-x', 'c++', '-c', HERE / 'loads.cu', '-o', work / 'loads.o'], check=True)
    names = subprocess.run([sys.executable, '-IB', ROOT / 'tools/shared_memory.py', work / 'loads.o'], capture_output=True, text=True, check=True).stdout.split()
    subprocess.run([cxx, '-pthread', *names, work / 'loads.o', Path(library).resolve(), '-o', work / 'loads'], check=True)
    return work / 'loads'


def answers(program, work, order='legacy'):
    env = {**os.environ, 'CUDA_EMU_WARP_ORDER': order}
    for part in ('loads', 'impl'):
        subprocess.run([program, part, work / f'{part}.bin'], check=True, env=env, timeout=300)
    return (work / 'loads.bin').read_bytes(), (work / 'impl.bin').read_bytes()


def main(work):
    mode = sys.argv[1]
    if mode == 'digests':
        loads, impl = Path(sys.argv[2]).read_bytes(), Path(sys.argv[3]).read_bytes()
        assert (loads, impl) == (rule_loads(), rule_impl()), 'the GB10 is not the rule'
        (HERE / 'gb10.txt').write_text('# GB10, CUDA 13.5 (V13.5.79), sm_121a, driver 580.196.07, gpuq gate job 2476, two equal runs: SHA-256 of the answers of each name\n'
                                       + ''.join(f'{k} {v}\n' for k, v in digests(loads, impl).items()))
        return
    gb10 = dict(l.split() for l in (HERE / 'gb10.txt').read_text().splitlines() if not l.startswith('#'))
    want = digests(rule_loads(), rule_impl())
    assert gb10 == want, 'gb10.txt is not the rule'
    if mode == 'replay':
        program = build(work / 'plain', ROOT / 'emu')
        for order in ORDERS:
            got = digests(*answers(program, work, order))
            wrong = sorted(k for k in gb10 if got[k] != gb10[k])
            assert not wrong, (order, wrong)
        print(f'{len(gb10)} names, {len(ORDERS)} orders of the warps: the answers of the GB10')
    elif mode == 'faults':
        for name, (file, old, new, hit) in FAULTS.items():
            emu = work / f'f{len(os.listdir(work))}' / 'emu'; shutil.copytree(ROOT / 'emu', emu)
            text = (emu / file).read_text(); assert text.count(old) == 1, (name, text.count(old)); (emu / file).write_text(text.replace(old, new))
            got = digests(*answers(build(emu.parent / 'build', emu), emu.parent))
            missed = sorted(k for k in gb10 if got[k] != gb10[k])
            assert set(missed) == hit, (name, missed)
            print(f'{name}: {", ".join(missed)} not the GB10, all others are')
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
