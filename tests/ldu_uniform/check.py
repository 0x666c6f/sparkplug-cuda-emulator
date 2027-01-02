# SPDX-License-Identifier: Apache-2.0
"""ldu through emu::uniform_load: five scenarios of lanes that meet at one address against a GB10 and a rule, three controls that must stop, and faults that
each must be caught. README.md says what each part holds.

check.py replay|stops|faults CXX LIBRARY OPT
check.py digests DIR     writes gb10.txt from s0.bin .. s4.bin that a GB10 printed"""
import hashlib, os, resource, shutil, signal, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
FORMS, THREADS, SLOT = 10, 48, 64
SIZE = [4, 2, 4, 8, 4, 8, 8, 16, 16, 4]    # bytes of the register(s) of each form
BYTES = [1, 2, 4, 8, 4, 8, 8, 16, 16, 4]   # bytes the form reads: u8 is zero-extended into 32 bits
SCENARIOS = range(5)
ORDERS = ['legacy', 'descending', 'interleaved:3', 'seeded:11']
STOPS = {5: 'ldu: the lanes that run it together read different addresses', 6: 'ldu: the lanes that run it together read different addresses',
         7: 'is no weight'}
FAULTS = {   # (file, old, new, what must happen)
    'lanes do not compare addresses': ('emu/cuda_emu.cpp', 'if (l[i]->in[0] != first->in[0] || l[i]->in[1] != first->in[1]) stop(', 'if (false) stop(', {'ends': (5, 6)}),
    'all lanes at any ldu meet': ('emu/cuda_emu.cpp', 'f[j]->fn == uniform_warp && f[j]->barrier == f[i]->barrier', 'f[j]->fn == uniform_warp', {'stops': (1,)}),
    'no read-only check': ('emu/cuda_emu.h', '  check_weight(p, N);\n#endif\n  if (reinterpret_cast<uintptr_t>(p) % N) stop("ldu', '#endif\n  if (reinterpret_cast<uintptr_t>(p) % N) stop("ldu', {'ends': (7,)}),
    'the bytes of the next place': ('emu/cuda_emu.h', '  memcpy(out, p, N);\n}', '  memcpy(out, static_cast<const char*>(p) + N, N);\n}', {'unlike': (0, 1, 2, 3, 4)}),
}


def weights():
    out = bytearray()
    for i in range(4096):
        x = (i + 1) * 0x9E3779B9 & 0xFFFFFFFF; x ^= x >> 15
        out.append(x >> 24 & 0xFF)
    return bytes(out)


def rule(s):
    """Each lane gets the bytes at its address, as a plain load: the GB10's answer for the scenarios where the lanes that meet agree."""
    w, out = weights(), bytearray(b'\xA5' * (FORMS * THREADS * SLOT))
    for f in range(FORMS):
        a = 256 * f
        for t in range(48 if s == 3 else 32):
            lane, warp, o = t % 32, t // 32, (f * THREADS + t) * SLOT
            def put(addr, off=0):
                out[o + off:o + off + SIZE[f]] = w[addr:addr + BYTES[f]] + bytes(SIZE[f] - BYTES[f])
            if s == 0: put(a)
            if s == 1: put(a + 16 if lane < 16 else a + 32)
            if s == 2: out[o + 63] = (lane * 3 + 1 if lane & 1 else lane // 2) & 0xFF; put(a + 48)
            if s == 3: put(a + 64 + 16 * warp)
            if s == 4:
                for i in range(4): put(a + 96 + 16 * i, 16 * i)
    return bytes(out)


def digest(b): return hashlib.sha256(b).hexdigest()


def build(work, emu, first=()):
    cxx, library, opt = sys.argv[2:5]
    work.mkdir(parents=True)
    flags = ['-std=c++17', '-w', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', f'-I{emu}', f'-I{emu / "include"}', '-include', 'nvcc.h']
    subprocess.run([cxx, *flags, f'-O{opt}', '-x', 'c++', '-c', HERE / 'ldu.cu', '-o', work / 'ldu.o'], check=True)
    names = subprocess.run([sys.executable, '-IB', ROOT / 'tools/shared_memory.py', work / 'ldu.o'], capture_output=True, text=True, check=True).stdout.split()
    subprocess.run([cxx, '-pthread', work / 'ldu.o', *first, *names, Path(library).resolve(), '-o', work / 'ldu'], check=True)
    return work / 'ldu'


def run(program, work, s, order='legacy'):
    """(return code, bytes, stderr)"""
    out = work / f's{s}.{order.replace(":", "_")}.bin'
    p = subprocess.run([program, str(s), out], capture_output=True, text=True, timeout=300, env={**os.environ, 'CUDA_EMU_WARP_ORDER': order},
                       preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)))
    return p.returncode, (out.read_bytes() if p.returncode == 0 else b''), p.stderr


def main(work):
    mode = sys.argv[1]
    if mode == 'digests':
        got = [(Path(sys.argv[2]) / f's{s}.bin').read_bytes() for s in SCENARIOS]
        assert got == [rule(s) for s in SCENARIOS], 'the GB10 is not the rule'
        (HERE / 'gb10.txt').write_text('# GB10, CUDA 13.5 (V13.5.79), sm_121a, driver 580.196.07, gpuq gate job 2656, two equal runs: SHA-256 of what each scenario wrote\n'
                                       + ''.join(f'{s} {digest(b)}\n' for s, b in zip(SCENARIOS, got)))
        return
    gb10 = dict(l.split() for l in (HERE / 'gb10.txt').read_text().splitlines() if not l.startswith('#'))
    assert gb10 == {str(s): digest(rule(s)) for s in SCENARIOS}, 'gb10.txt is not the rule'
    if mode == 'replay':
        program = build(work / 'plain', ROOT / 'emu')
        for order in ORDERS:
            for s in SCENARIOS:
                rc, b, err = run(program, work, s, order)
                assert rc == 0 and digest(b) == gb10[str(s)], (order, s, rc, err[-300:])
        print(f'{len(SCENARIOS)} scenarios of lanes that meet at one address, 10 forms, in {len(ORDERS)} orders of the lanes: the bytes of the GB10')
    elif mode == 'stops':
        program = build(work / 'plain', ROOT / 'emu')
        for order in ORDERS:
            for s, text in STOPS.items():
                rc, b, err = run(program, work, s, order)
                assert rc == -signal.SIGABRT and text in err, (order, s, rc, err[-300:])
        print(f'each lane at its own address, two addresses at one site, and memory that is no weight: each stops, in {len(ORDERS)} orders')
    elif mode == 'faults':
        for n, (name, (file, old, new, want)) in enumerate(FAULTS.items()):
            root = work / f'f{n}'
            shutil.copytree(ROOT / 'emu', root / 'emu')
            text = (root / file).read_text(); assert text.count(old) == 1, (name, text.count(old)); (root / file).write_text(text.replace(old, new))
            first = []
            if file.endswith('.cpp'):   # its own copy of the scheduler, in front of the one in the library
                cxx, opt = sys.argv[2], sys.argv[4]
                subprocess.run([cxx, '-std=c++17', '-w', f'-O{opt}', '-pthread', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-fno-strict-aliasing', '-ffp-contract=off', f'-I{root / "emu"}', f'-I{root / "emu/include"}', '-c', root / file, '-o', root / 'core.o'], check=True)
                first = [root / 'core.o']
            program = build(root / 'build', root / 'emu', first)
            for how, scenarios in want.items():
                for s in scenarios:
                    rc, b, err = run(program, root, s)
                    if how == 'ends': assert rc == 0, (name, s, rc, err[-200:])
                    if how == 'stops': assert rc == -signal.SIGABRT and STOPS[5] in err, (name, s, rc, err[-200:])
                    if how == 'unlike': assert rc == 0 and digest(b) != gb10[str(s)], (name, s, rc)
            for s in SCENARIOS:   # all else as without the fault
                if s in want.get('stops', ()) or s in want.get('unlike', ()): continue
                rc, b, err = run(program, root, s); assert rc == 0 and digest(b) == gb10[str(s)], (name, 'other', s, rc, err[-200:])
            print(f'{name}: ' + '; '.join(f'scenarios {list(v)} {k}' for k, v in want.items()) + ', all other scenarios are the GB10')
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
