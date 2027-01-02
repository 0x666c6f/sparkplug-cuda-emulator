# SPDX-License-Identifier: Apache-2.0
"""Memory-ordered ld/st of .cluster scope: the 132 forms of forms.py and a release/acquire handoff in a cluster of two blocks against a GB10 and a rule,
the 1,276 hinted spellings of their 44 global bases, and faults that each must be caught.

check.py replay|handoff|hinted|faults CXX LIBRARY OPT
check.py digests FORMS HANDOFF     writes gb10.txt from what a GB10 printed"""
import hashlib, os, resource, shutil, struct, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE)]
import forms  # noqa: E402
LANES, M = 32, (1 << 64) - 1
ORDERS = [('legacy', 'ascending'), ('descending', 'descending'), ('interleaved:3', 'seeded:7')]   # (warps, blocks)
GUARD = 0xA5A5A5A5A5A5A5A5
FAULTS = {   # (file, old, new, what must happen)
    # The scalar loop assigns shared here. The vector loop uses the same scope and space loops.
    'no .cluster scope in the translator': (
        'tools/inline_ptx.py',
        "for scope in ('cta', 'cluster', 'gpu', 'sys'):\n                for sp in ('global', 'shared', 'shared::cta'):\n                    shared = sp != 'global'",
        "for scope in ('cta', 'gpu', 'sys'):\n                for sp in ('global', 'shared', 'shared::cta'):\n                    shared = sp != 'global'",
        'refused'),
    'ordered loads flip bit 0': ('emu/ptx_mem_order.h', '  return ::emu::bits<Out>(bits_val);', '  bits_val ^= Raw(1);\n  return ::emu::bits<Out>(bits_val);', 'loads'),
    'ordered stores flip bit 0': ('emu/ptx_mem_order.h', '  Raw bits_val = ::emu::bits<Raw>(value);', '  Raw bits_val = ::emu::bits<Raw>(value) ^ Raw(1);', 'stores'),
}


def value(f, t):
    x = (f * 32 + t + 1) * 0x9E3779B97F4A7C15 & M; x ^= x >> 29
    return {1: 0x7FF0000000000001 ^ f << 8, 2: 1 << 63, 3: M, 4: 0x7F8000017C01}.get(t % 8, x)


def rule_forms():
    out = bytearray()
    for f, (op, load, sp, t, k, c, w) in enumerate(forms.forms()):
        for lane in range(LANES):
            mask = (1 << 8 * w) - 1
            out += struct.pack('<Q', GUARD & ~mask | value(f, lane) & mask)
    return bytes(out)


def rule_handoff():
    w = [GUARD] * 16
    w[0:5] = [1, 0x8123, 0xC0FFEE01, 0x8000000000000001, 1 << 63]
    for rank in (0, 1): w[8 + 4 * rank:11 + 4 * rank] = [2, 0x5EED0001 + rank, 0x7FF0000000000001]
    return struct.pack('<16Q', *w)


def digests(f, h):
    d = {op: hashlib.sha256(f[i * LANES * 8:(i + 1) * LANES * 8]).hexdigest() for i, (op, *_) in enumerate(forms.forms())}
    d['handoff'] = hashlib.sha256(h).hexdigest()
    return d


def build(work, root):
    cxx, library, opt = sys.argv[2:5]
    work.mkdir(parents=True)
    subprocess.run([sys.executable, '-IB', HERE / 'forms.py', work / 'forms.inc'], check=True)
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
    for mode in ('forms', 'handoff'):
        subprocess.run([program, mode, work / f'{mode}.bin'], check=True, env=env, timeout=300)
    return (work / 'forms.bin').read_bytes(), (work / 'handoff.bin').read_bytes()


def hinted(root):
    """Each hinted spelling, alone in an asm statement, is lowered to the code of its base of .cluster scope; a .L2::cache_hint spelling also checks its policy operand."""
    sys.path.insert(0, str(root / 'tools'))
    import importlib; ptx = importlib.import_module('inline_ptx'); importlib.reload(ptx)
    sys.path.remove(str(root / 'tools'))
    spellings = (HERE / 'hinted.txt').read_text().split()
    bases = {op for op, *_ in forms.forms() if '.global.' in op}
    wrong = []
    def program(s, pol, load, k, c, use):
        extra, more = (', %2' if use else '', ', "l"(q)') if pol else ('', '')
        body = f'{s} %0, [%1]{extra};' if load else f'{s} [%0], %1{extra};'
        ops = f': "={k}"(r) : "l"(p){more}' if load else f': : "l"(p), "{k}"(r){more}'
        return f'void f(unsigned long p, unsigned long q) {{ {c} r = 0; {ptx.MARKER} ("{body}" {ops} : "memory"); }}'
    for s in spellings:
        base = ptx.hinted_base(s)
        load, t = s.startswith('ld.'), s.rsplit('.', 1)[1]
        k, c = {'f32': ('f', 'float'), 'f64': ('d', 'double')}.get(t, ({'16': 'h', '32': 'r', '64': 'l'}[t[1:]], 'unsigned long'))
        pol = '.L2::cache_hint' in s
        try:
            code = ptx.translate(program(s, pol, load, k, c, True), strict=True)[0]
            want = ptx.translate(program(base, pol, load, k, c, False), strict=True)[0]
        except ptx.Refuse as e:
            wrong.append(f'{s}: {e}'); continue
        if base not in bases: wrong.append(f'{s}: base {base}')
        elif code.replace('::emu::ptx::policy(cuda_emu_ptx_2); ', '') != want: wrong.append(f'{s}: not the code of {base}')
        elif pol != ('::emu::ptx::policy(cuda_emu_ptx_2);' in code): wrong.append(f'{s}: policy operand')
    return len(spellings), wrong


def main(work):
    mode = sys.argv[1]
    if mode == 'digests':
        f, h = Path(sys.argv[2]).read_bytes(), Path(sys.argv[3]).read_bytes()
        assert (f, h) == (rule_forms(), rule_handoff()), 'the GB10 is not the rule'
        (HERE / 'gb10.txt').write_text('# GB10, CUDA 13.5 (V13.5.79), sm_121a, driver 580.196.07, gpuq gate job 2526, two equal runs: SHA-256 of the 32 lanes of each form, and of the handoff\n'
                                       + ''.join(f'{k} {v}\n' for k, v in digests(f, h).items()))
        return
    gb10 = dict(l.split() for l in (HERE / 'gb10.txt').read_text().splitlines() if not l.startswith('#'))
    assert gb10 == digests(rule_forms(), rule_handoff()), 'gb10.txt is not the rule'
    if mode in ('replay', 'handoff'):
        program, why = build(work / 'plain', ROOT); assert program, why
        for warps, blocks in ORDERS:
            got = digests(*run(program, work, warps, blocks))
            keys = ['handoff'] if mode == 'handoff' else [k for k in gb10 if k != 'handoff']
            wrong = [k for k in keys if got[k] != gb10[k]]
            assert not wrong, (warps, blocks, wrong[:5])
        print(f'{len(gb10) - 1} forms of .cluster scope, 32 lanes each' if mode == 'replay' else 'a release/acquire handoff of .cluster scope across two blocks and two warps',
              f'in {len(ORDERS)} orders: the bytes of the GB10')
    elif mode == 'hinted':
        n, wrong = hinted(ROOT)
        assert n == 1276 and not wrong, (n, wrong[:5])
        print(f'{n} hinted spellings of the 44 global bases of .cluster scope: each lowered to the code of its base')
    elif mode == 'faults':
        for name, (file, old, new, what) in FAULTS.items():
            root = work / f'f{len(os.listdir(work))}'
            for part in ('emu', 'tools'): shutil.copytree(ROOT / part, root / part)
            text = (root / file).read_text(); assert text.count(old) == 1, (name, text.count(old)); (root / file).write_text(text.replace(old, new))
            program, why = build(root / 'build', root)
            if what == 'refused':
                n, wrong = hinted(root)
                assert program is None and '.cluster.' in why and len(wrong) == n, (name, why[-200:], len(wrong))
                print(f'{name}: the program and all {n} hinted spellings are refused')
                continue
            got = digests(*run(program, root))
            missed = {k for k in gb10 if got[k] != gb10[k]} - {'handoff'}
            want = {op for op, load, *_ in forms.forms() if load == (what == 'loads')}
            assert missed == want and got['handoff'] != gb10['handoff'], (name, len(missed), len(want))
            print(f'{name}: the {len(want)} {what} and the handoff are not the GB10, all others are')
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
