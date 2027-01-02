# SPDX-License-Identifier: Apache-2.0
"""The 800 FP16, BF16 and f32-vector atom/red .add spellings (forms.py) against a GB10 and a rule, and faults that each must be caught.
README.md says what each part holds.

check.py replay|faults CXX LIBRARY OPT
check.py digests FORMS JOBS     writes gb10.txt from what a GB10 printed"""
import hashlib, os, resource, shutil, subprocess, sys, tempfile
from fractions import Fraction
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE)]
import forms  # noqa: E402
LANES, SLOT, SLOTS = 32, 16, 17
OLD, MEM = LANES * SLOT, SLOTS * SLOT
ORDERS = [('legacy', 'ascending'), ('descending', 'descending'), ('interleaved:3', 'seeded:7')]   # (warps, blocks)
FORMAT = {'f16': (5, 10), 'bf16': (8, 7), 'f32': (8, 23)}
PARTS = ('olds of own words', 'olds at one word', 'own words', 'one word')
FAULTS = {   # (file, [(old, new)], the rule the faulty program must give instead)
    'no new spellings in the translator': ('tools/inline_ptx.py', [('FLOAT_ADD_ORDERS = dict(floating_order_forms())\n', 'FLOAT_ADD_ORDERS = {}\n')], 'refused'),
    'rounding toward zero': ('emu/ptx_inline.h', [('rounding::add<rounding::F32, rounding::rn>(x, y)', 'rounding::add<rounding::F32, rounding::rz>(x, y)'),
                                                  ('rounding::add<ShortRegister<Kind>, rounding::rn>(', 'rounding::add<ShortRegister<Kind>, rounding::rz>(')], 'rz'),
    'a lost update: the add drops what was there': ('emu/ptx_inline.h', [('return atomic_sum<Kind>(old, arg, !in_block && !NoFtz); };',
                                                                           'return atomic_sum<Kind>(0, arg, !in_block && !NoFtz); };')], 'lost'),
    'the wrong lane of a vector or pair': ('emu/ptx_inline.h', [('memcpy(&arg, reinterpret_cast<const uint8_t*>(input.v) + i, sizeof(T));',
                                                                 'memcpy(&arg, reinterpret_cast<const uint8_t*>(input.v) + (i ^ sizeof(T)) % bytes, sizeof(T));')], 'swap'),
}


def add(a, b, fmt, mode='rn', flush=False):
    """a + b of one format, rounded as `mode` says (rn or rz), with subnormal inputs and outputs made zeros if `flush`. Every NaN is the one
    of all ones but the sign."""
    E, Mb = FORMAT[fmt]; width = 1 + E + Mb; bias = (1 << (E - 1)) - 1; top = (1 << E) - 1
    nan, sign_bit = (1 << (width - 1)) - 1, 1 << (width - 1)

    def parts(x):
        s, e, m = x >> (width - 1), (x >> Mb) & top, x & ((1 << Mb) - 1)
        if flush and e == 0: m = 0
        return s, e, m

    (sa, ea, ma), (sb, eb, mb) = parts(a), parts(b)
    if (ea == top and ma) or (eb == top and mb): return nan
    if ea == top and eb == top: return nan if sa != sb else a & ~((1 << Mb) - 1)
    if ea == top: return (sa << (width - 1)) | (top << Mb)
    if eb == top: return (sb << (width - 1)) | (top << Mb)

    def val(s, e, m):
        v = Fraction(m, 1 << Mb) * (Fraction(2) ** (1 - bias)) if e == 0 else Fraction((1 << Mb) + m, 1 << Mb) * Fraction(2) ** (e - bias)
        return -v if s else v

    s = val(sa, ea, ma) + val(sb, eb, mb)
    if s == 0:
        return sign_bit if (sa and sb) else 0
    neg, x = s < 0, abs(s)
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if Fraction(2) ** e > x: e -= 1
    e = max(e, 1 - bias)
    q = x / Fraction(2) ** (e - Mb)
    n = q.numerator // q.denominator
    if mode == 'rn':
        r = q - n
        if r > Fraction(1, 2) or (r == Fraction(1, 2) and n % 2): n += 1
    # n is the significand at the quantum of exponent e (subnormal when e is the least and n < 2^Mb)
    if n >> (Mb + 1): n >>= 1; e += 1
    if e > bias or (e == bias and n >> (Mb + 1)):
        mag = (top << Mb) if mode == 'rn' else ((top - 1) << Mb) | ((1 << Mb) - 1)
    elif n < (1 << Mb):
        mag = 0 if flush else n
    else:
        mag = ((e + bias) << Mb) | (n - (1 << Mb))
    return (sign_bit if neg else 0) | mag


def rule(fault=None):
    """What each case gives: the olds that the lanes of their own words get (memory's first value), the 16 olds at one word (the multiset
    k times the addend, k = 0 to 15), their own words (memory plus what they add) and the one word (16 times the addend)."""
    out = bytearray()
    for f, (op, atom, sp, (tail, comps, cb, fmt, *_)) in enumerate(forms.forms()):
        flush = fmt == 'f32' and sp != 2
        mode = 'rz' if fault == 'rz' else 'rn'
        w = comps * cb
        old = bytearray(b'\xA5' * OLD); mem = bytearray(b'\xA5' * MEM)
        for c in range(comps):
            addend = forms.CONTENDED[fmt][c]
            for t in range(16):
                a, b = forms.value(f, t, c, 0, fmt), forms.value(f, t, c, 1, fmt) if fault != 'swap' or comps == 1 else forms.value(f, t, c ^ 1, 1, fmt)
                if atom: old[t * SLOT + c * cb:t * SLOT + (c + 1) * cb] = a.to_bytes(cb, 'little')
                mem[t * SLOT + c * cb:t * SLOT + (c + 1) * cb] = add(0 if fault == 'lost' else a, b, fmt, mode, flush).to_bytes(cb, 'little')
            b = addend if fault != 'swap' or comps == 1 else forms.CONTENDED[fmt][c ^ 1]
            seen, word = [], 0
            for _ in range(16):
                seen.append(word); word = add(0 if fault == 'lost' else word, b, fmt, mode, flush)
            if atom:
                for t, x in enumerate(sorted(seen)):
                    old[(16 + t) * SLOT + c * cb:(16 + t) * SLOT + (c + 1) * cb] = x.to_bytes(cb, 'little')
            mem[16 * SLOT + c * cb:16 * SLOT + (c + 1) * cb] = word.to_bytes(cb, 'little')
        out += old + mem
    return bytes(out)


def digests(b):
    """SHA-256 of each part of each case."""
    out = {}
    for i, (op, *_) in enumerate(forms.forms()):
        c = b[i * (OLD + MEM):(i + 1) * (OLD + MEM)]
        for name, part in zip(('own-olds', 'one-olds', 'own-words', 'one-word'), (c[:16 * SLOT], c[16 * SLOT:OLD], c[OLD:OLD + 16 * SLOT], c[OLD + 16 * SLOT:])):
            out[f'{op}/{name}'] = hashlib.sha256(part).hexdigest()
    return out


def build(work, root):
    cxx, library, opt = sys.argv[2:5]
    work.mkdir(parents=True)
    subprocess.run([sys.executable, '-IB', HERE / 'forms.py', work / 'cases.inc'], check=True)
    flags = ['-std=c++17', '-w', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', '-DCUDA_EMU_ATOMICS',
             f'-I{root / "emu"}', f'-I{root / "emu/include"}', f'-I{work}', '-include', 'nvcc.h']
    subprocess.run([cxx, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / 'replay.cu', '-o', work / 'in.ii'], check=True)
    t = subprocess.run([sys.executable, '-IB', root / 'tools/inline_ptx.py', work / 'in.ii', '-o', work / 'out.ii', '--strict'], capture_output=True, text=True)
    if t.returncode: return None, t.stdout + t.stderr
    subprocess.run([cxx, *flags, f'-O{opt}', '-c', work / 'out.ii', '-o', work / 'one.o'], check=True)
    names = subprocess.run([sys.executable, '-IB', root / 'tools/shared_memory.py', work / 'one.o'], capture_output=True, text=True, check=True).stdout.split()
    subprocess.run([cxx, '-pthread', work / 'one.o', *names, Path(library).resolve(), '-latomic', '-o', work / 'replay'], check=True)
    return work / 'replay', ''


def run(program, work, warps='legacy', blocks='ascending'):
    env = {**os.environ, 'CUDA_EMU_WARP_ORDER': warps, 'CUDA_EMU_BLOCK_ORDER': blocks}
    subprocess.run([program, 'forms', work / 'forms.bin'], check=True, env=env, timeout=600)
    return (work / 'forms.bin').read_bytes()


def main(work):
    mode = sys.argv[1]
    if mode == 'digests':
        b = Path(sys.argv[2]).read_bytes()
        want = rule()
        bad = sorted({k for k, v in digests(b).items() if digests(want)[k] != v})
        assert b == want, ('the GB10 is not the rule', len(bad), bad[:6])
        (HERE / 'gb10.txt').write_text('# GB10, CUDA 13.5 (V13.5.79), sm_121, driver 580.196.07, gb10-probe gpuq gate jobs ' + sys.argv[3]
                                       + ', three equal runs: SHA-256 of each part of each case\n' + ''.join(f'{k} {v}\n' for k, v in digests(b).items()))
        return
    gb10 = dict(l.split() for l in (HERE / 'gb10.txt').read_text().splitlines() if not l.startswith('#'))
    assert gb10 == digests(rule()), 'gb10.txt is not the rule'
    if mode == 'replay':
        program, why = build(work / 'plain', ROOT); assert program, why
        for warps, blocks in ORDERS:
            got = digests(run(program, work, warps, blocks))
            wrong = [k for k in gb10 if got[k] != gb10[k]]
            assert not wrong, (warps, blocks, len(wrong), wrong[:5])
        print(f'{len(forms.forms())} FP16, BF16 and f32-vector atom/red .add spellings, 32 lanes each (16 at one word), in {len(ORDERS)} orders: the bytes of the GB10')
    elif mode == 'faults':
        for n, (name, (file, edits, what)) in enumerate(FAULTS.items()):
            root = work / f'f{n}'
            for part in ('emu', 'tools'): shutil.copytree(ROOT / part, root / part)
            text = (root / file).read_text()
            for old, new in edits:
                assert text.count(old) == 1, (name, old, text.count(old)); text = text.replace(old, new)
            (root / file).write_text(text)
            program, why = build(root / 'build', root)
            if what == 'refused':
                assert program is None and '.add' in why, (name, why[-200:])
                print(f'{name}: the program is refused'); continue
            got = digests(run(program, root))
            faulty = digests(rule(what))
            missed = {k for k in gb10 if got[k] != gb10[k]}
            want = {k for k in gb10 if faulty[k] != gb10[k]}
            assert got == faulty and missed == want and want, (name, len(missed), len(want), sorted(missed ^ want)[:4])
            print(f'{name}: exactly the {len(want)} parts that the faulty rule changes are not the GB10 ({len({k.split("/")[0] for k in want})} forms)')
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
