"""wmma.load, wmma.store and wmma.mma as inline PTX, and small instructions of memory, against a GB10. README.md says what each part holds.

check.py wmma|memory|faults|names|stops CXX OPT LIBRARY
check.py races CXX OPT RACES LIBRARY"""
import hashlib
import itertools
import os
import re
import resource
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import make  # noqa: E402

FLAGS = ['-std=c++17', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}', f'-I{HERE}']
RACES = ['-DCUDA_EMU_SHARED_RACES', '-fno-lto', '-fsanitize=thread', '--param=tsan-distinguish-volatile=1', '-fno-builtin-memcpy', '-fno-builtin-memmove', '-fno-builtin-memset']  # of cuda_emulator::races
# What one GB10 (sm_121a, CUDA 13.5) wrote on 29 December 2026, twice the same: bytes and SHA-256
GB10 = {'wmma': (13565952, '54863c17635a8442fd3491d6b0f9611f31ef8ae2b9001d326680251908302bfa'),
        'memory': (294912, 'dad4c17594fdf503f43dbdbf795f950a201744beb70948a25e7106b26802df52')}
FAULTS = {
    'wmma': {'another rounding': ('m8n8k4.rz.f64', 'm8n8k4.rp.f64'), 'a sum with no end': ('.s32.s8.s8.s32.satfinite', '.s32.s8.s8.s32'), 'columns for rows': ('wmma.load.a.sync.aligned.row.m8n32k16', 'wmma.load.a.sync.aligned.col.m8n32k16'),
             'another operation': ('wmma.mma.xor.popc', 'wmma.mma.and.popc'), 'columns stored as rows': ('wmma.store.d.sync.aligned.col.m16n16k8', 'wmma.store.d.sync.aligned.row.m16n16k8')},
    'memory': {'a class that a new address keeps': ('"global_address.shared::cta', '"global_address.alloc_same.shared::cta'), 'zeros of another place': ('[%0+16], %1, 0;', '[%0+24], %1, 0;'),
               'another class': ('"alloc_small.shared::cta', '"alloc_large.shared::cta'), 'the other line discarded': ('discard.L2 [%0], 128', 'discard.L2 [%0+128], 128')},
}
ONE = 'wmma.load.a.sync.aligned.row.m16n16k16.f16 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;" : ' + ', '.join(f'"=r"(r[{i}])' for i in range(8)) + ' : '
SHARED_ONE = ONE.replace("m16n16k16.f16", "m16n16k16.shared::cta.f16")
STOPS = {  # a statement, and the words when it runs, or None where the translator or the compiler refuses it
    ONE + '"l"(p), "r"(16)': '', ONE + '"l"(p + 4), "r"(18)': '', ONE + '"l"(p + 2), "r"(16)': 'a GB10 refuses this address', ONE + '"l"(p), "r"(19)': 'a GB10 cuts this stride short', ONE + '"l"(p), "r"(threadIdx.x < 7 ? 16 : 32)': 'different addresses or strides',
    SHARED_ONE + '"r"(at(smem) + 512), "r"(16)': '',
    SHARED_ONE + '"r"(at(smem) + 516), "r"(16)': "shared memory",
    SHARED_ONE + '"r"(at(smem)), "r"(19)': "a GB10 cuts this stride short",
    'st.bulk.shared::cta [%0], %1, 0;" : : "r"(at(smem)), "r"(16)': '', 'st.bulk.shared::cta [%0], %1, 0;" : : "r"(at(smem) + 4), "r"(16)': 'not a multiple of 8', 'st.bulk.shared::cta [%0], %1, 0;" : : "r"(at(smem)), "r"(12)': 'no multiple of 8',
    'st.bulk.shared::cta [%0], %1, 0;" : : "r"(at(smem) + 8), "r"(4096)': "shared memory", 'st.bulk [%0], %1, 0;" : : "l"(p), "r"(16)': "outside the launch's shared memory", 'st.bulk.shared::cta [%0], %1, 1;" : : "r"(at(smem)), "r"(16)': None,
    'discard.L2 [%0], 128;" : : "l"(p + 8)': 'not a multiple of 128', 'discard.L2 [%0], 128;" : : "l"(smem)': 'address binding', 'discard.L2 [%0], 64;" : : "l"(p)': None, 'applypriority.L2::evict_normal [%0], 128;" : : "l"(p + 64)': 'not a multiple of 128',
    'tensormap.replace.tile.alloc_large.shared::cta.b1024 [%0];" : : "r"(at(smem))': 'no tensor map', 'tensormap.replace.tile.alloc_same.shared::cta.b1024 [%0];" : : "r"(at(smem))': None,
}
REFUSED = ['row.col.m16n16k16.s32.s8.u8.s32', 'row.col.m16n16k16.s32.u4.u4.s32', 'row.col.m16n16k16.f16.f16.f16.f16', 'row.col.m16n16k16.rz.f16.f16', 'row.col.m16n16k16.f16.f16.satfinite', 'row.row.m8n8k32.s32.u4.u4.s32', 'row.col.m16n16k8.f16.f16', 'row.m16n16k16.f16.f16',
           'row.col.m16n16k16.f16.bf16.bf16.f16', 'row.col.m8n8k4.f32.f64.f64.f64', 'row.col.m8n8k128.s32.b1.b1.s32', 'row.col.m16n16k16.global.f16.f16', 'row.col.m16n8k16.f16.f16']


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=400, **more)


def build(work, source, changes=(), flags=()):
    """The program, or None with what the translator or the compiler says."""
    cxx, opt, *libraries = sys.argv[2:]
    raw, low = work / 'raw.ii', work / 'low.ii'
    text = work / 'source.cu'
    text.write_text(source.replace('../ptx_bulk/common.h', str(ROOT / 'tests/ptx_bulk/common.h')))
    run(cxx, *FLAGS, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', text, '-o', raw, check=True)
    text = raw.read_text()
    for old, new in changes:
        assert old in text, old
        text = text.replace(old, new)
    raw.write_text(text)
    done = run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', raw, '-o', low, '--strict', capture_output=True, text=True)
    if done.returncode:
        return None, done.stderr
    done = run(cxx, *FLAGS, *flags, f'-O{opt}', '-c', low, '-o', work / 'low.o', capture_output=True, text=True)
    if done.returncode:
        return None, done.stderr
    run(cxx, '-pthread', work / 'low.o', *[Path(x).resolve() for x in libraries], '-o', work / 'program', check=True)
    return work / 'program', ''


def source(part):
    return make.source() if part == 'wmma' else (HERE / 'memory.cu').read_text()


def written(work, part, changes=(), orders=('ascending', 'descending', 'seeded:3')):
    program, said = build(work, source(part), changes)
    assert program, said
    result = []
    for order in orders:
        done = run(program, work / 'out', env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order}, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        result.append((order, (work / 'out').read_bytes() if not done.returncode else done.stderr))
    return result


def replay(work, part):
    for order, data in written(work, part):
        assert isinstance(data, bytes), data
        assert (len(data), hashlib.sha256(data).hexdigest()) == GB10[part], (order, len(data), hashlib.sha256(data).hexdigest())
        print(f'{order}: {len(data)} bytes, as on a GB10')


def faults(work, _):
    def one(job):
        i, (part, what, change) = job
        (work / str(i)).mkdir()
        return part, what, written(work / str(i), part, [change], ['ascending'])[0][1]
    jobs = [(part, what, change) for part, all_ in FAULTS.items() for what, change in all_.items()]
    with ThreadPoolExecutor(4) as pool:
        for part, what, data in pool.map(one, enumerate(jobs)):
            assert 'cuda_emu: ' in data if isinstance(data, str) else hashlib.sha256(data).hexdigest() != GB10[part][1], what
            print(f'{what}: {data.strip() if isinstance(data, str) else "shows"}')


def names(work, _):
    """Every load and store by use, layout, shape and type: as many registers as ptxas takes, and none where it takes none."""
    have = {tuple(line.split()[:4]): int(line.split()[4]) for line in (HERE / 'fragments.txt').read_text().splitlines()}
    lines = []
    for use, layout, shape, t in itertools.product('abcd', make.LAYOUTS, make.SHAPES, make.BITS):
        place = f"tile('{'c' if use == 'd' else use}', {', '.join(map(str, make.SHAPES[shape]))}, Type::{t}), {str(layout == 'row').lower()}"
        lines.append(f'static_assert(registers({place}) == {have.pop((use, layout, shape, t), 0)}, "{use} {layout} {shape} {t}");')
    assert not have, have
    (work / 'names.cpp').write_text('#include "cuda_builtins.h"\n#include "ptx_wmma.h"\nusing namespace emu::ptx::wmma;\n' + '\n'.join(lines) + '\n')
    run(sys.argv[2], *FLAGS, '-fsyntax-only', work / 'names.cpp', check=True)
    print(f'{len(lines)} loads and stores, and what ptxas says of each')


def stops(work, _):
    def kernel(statement):
        return ('#include "../ptx_bulk/common.h"\n__global__ void k(Byte* p, U* out) {\n  SHARED\n  U r[8] = {};\n  asm volatile("' + statement + ' : "memory");\n  out[threadIdx.x] = r[0] + smem[0];\n}\n'
                'int main() {\n  Gpu<Byte> in(4096);\n  Gpu<U> out(32);\n  Byte* const first = (Byte*)(((L)in.p + 127) & ~L(127));\n  launch(1, 32, 1, 1024, k, first, out.p);\n}\n')

    def one(job):
        i, (statement, words) = job
        (work / str(i)).mkdir()
        program, said = build(work / str(i), kernel(statement))
        if words is None or not program:
            return statement, words is None and program is None, said
        done = run(program, capture_output=True, text=True)
        return statement, words in done.stderr and bool(words) == bool(done.returncode), done.stderr
    group = lambda first, n: '{' + ', '.join(f'%{i}' for i in range(first, first + n)) + '}'
    refused = {f'wmma.mma.sync.aligned.{x} {group(0, 4)}, {group(4, 8)}, {group(12, 8)}, {group(20, 4)};" : ' + ', '.join(f'"=r"(r[{i}])' for i in range(4)) + ' : ' + ', '.join(['"r"(1)'] * 20): None for x in REFUSED}
    with ThreadPoolExecutor(4) as pool:
        for statement, good, said in pool.map(one, enumerate({**STOPS, **refused}.items())):
            assert good, (statement, said)
    print(f'{sum(x == "" for x in STOPS.values())} statements run, {sum(bool(x) for x in STOPS.values())} stop, {sum(x is None for x in STOPS.values()) + len(refused)} are refused')


def races(work, _):
    """Loads and stores of a warp are those of its lanes: two warps at one matrix race, and one warp behind a barrier does not."""
    text = '''#include "../ptx_bulk/common.h"
__global__ void k(Byte* p, U wait) {
  SHARED
  float r[8];
  for (float& x : r) x = 1;
  if (threadIdx.x < 32) asm volatile("wmma.store.d.sync.aligned.row.m16n16k16.shared::cta.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" : : "r"(at(smem)), "f"(r[0]), "f"(r[1]), "f"(r[2]), "f"(r[3]), "f"(r[4]), "f"(r[5]), "f"(r[6]), "f"(r[7]) : "memory");
  if (wait) __syncthreads();
  if (threadIdx.x >= 32) asm volatile("wmma.load.c.sync.aligned.row.m16n16k16.shared::cta.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];" : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]) : "r"(at(smem)) : "memory");
  ((float*)p)[threadIdx.x] = r[0];
}
int main(int argc, char**) {
  Gpu<Byte> out(1024);
  launch(1, 64, 1, 1024, k, out.p, U(argc == 1));
}
'''
    program, said = build(work, text, flags=RACES)
    assert program, said
    good, bad = run(program, capture_output=True, text=True), run(program, 'race', capture_output=True, text=True)
    assert not good.returncode, good.stderr
    assert bad.returncode and 'race' in bad.stderr, bad.stderr
    print('a store and a load of two warps:', bad.stderr.strip().splitlines()[0])


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix='ptx-wmma-') as folder:
        {'faults': faults, 'names': names, 'stops': stops, 'races': races}.get(sys.argv[1], replay)(Path(folder), sys.argv[1])
