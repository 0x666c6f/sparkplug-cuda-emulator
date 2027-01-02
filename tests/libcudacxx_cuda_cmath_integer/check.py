"""check.py --inputs IN writes the name of the inputs, which integer.cu makes itself. check.py FILE: the answers of integer.cu against gb10.txt,
and against the whole numbers of Python, which have no width. -v lists the cases that are not the exact numbers, the GB10 too."""
import hashlib, math, pathlib, struct, sys
M = 0xFFFFFFFF; N = 16384
def mix(v): v ^= v >> 16; v = v * 0x85EBCA6B & M; v ^= v >> 13; v = v * 0xC2B2AE35 & M; return v ^ v >> 16
def operand(i, k, bits):
    r = mix((i * 2 + k + 0x9E3779B9) & M); ones = (1 << bits) - 1; near = (r >> 8 & 7) - 3; c = r & 7
    if c < 3: v = (0, ones >> 1, ones)[c] + near
    elif c < 5: v = (1 << (r >> 11) % bits) + (0 if r & 8 else near)
    else:
        v = 0
        for j in range(4): v = v << 32 | mix((r + j * 0x1234567) & M)
        if r & 1: v = (v & ones) >> (r >> 8) % bits
    return v & ones
E10 = [10 ** k for k in range(40)]
def log10(v): return next(k for k in range(40) if v < E10[k + 1])
NAMES = 'mul_hi isqrt ilog2 ceil_ilog2 ilog10 ipow neg uabs ceil_div round_up round_down is_power_of_two next_power_of_two prev_power_of_two fast_mod_div/ fast_mod_div%'.split()
def exact(f, a, b, e, n, signed):
    ones = (1 << n) - 1; top = ones >> signed; x, y = ((v - (1 << n) if signed and v >> n - 1 else v) for v in (a, b)); up = a & top or 1; low, of = a & top >> 1, (b & top >> 1) or 1; d = (b & top) or 1; m = (a & top >> 2) + 1
    return (x * y >> n if f == 0 else math.isqrt(a & top) if f == 1 else up.bit_length() - 1 if f == 2 else (up - 1).bit_length() if f == 3 else log10(up) if f == 4 else pow(x, e, 1 << n) if f == 5 else -x if f == 6 else abs(x) if f == 7
            else -(-(a & top) // d) if f == 8 else -(-low // of) * of if f == 9 else low // of * of if f == 10 else up & up - 1 == 0 if f == 11 else 1 << (m - 1).bit_length() if f == 12 else 1 << up.bit_length() - 1 if f == 13 else (a & top) // d if f == 14 else (a & top) % d) & ones
HEAD = b'cuda-cmath-integer 10 types 16 functions 16384 inputs mix 0x9E3779B9\n'
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(HEAD); sys.exit()
    data = open(sys.argv[1], 'rb').read(); assert len(data) == 160 * N * 16, len(data); g = pathlib.Path(__file__).with_name('gb10.txt'); gold = [l.split()[0] for l in g.read_text().splitlines()[1:]] if g.exists() else None; other = inexact = 0
    for t in range(10):
        n, signed = 8 << t // 2, t % 2; X = [(operand(i, 0, n), operand(i, 1, n), mix(i + 77) % 140) for i in range(N)]
        for f in range(16):
            part = data[(t * 16 + f) * N * 16:][:N * 16]; name = f'{NAMES[f]} {"ui"[signed]}{n}'; got = [l | h << 64 for l, h in struct.iter_unpack('<QQ', part)]
            w = [i for i, v in enumerate(X) if exact(f, *v, n, signed) != got[i]]; inexact += bool(w)
            miss = gold and hashlib.sha256(part).hexdigest() != gold[t * 16 + f]; other += bool(miss)
            if w and (not gold or miss or '-v' in sys.argv): i = w[0]; print(name, len(w), 'not exact, first', [hex(v) for v in X[i][:2]], 'e', X[i][2], 'got', hex(got[i]), 'exact', hex(exact(f, *X[i], n, signed)))
            elif miss: print(name, 'not the GB10, but exact')
    print(f'160 cases, {160 * N} answers, {other if gold else "?"} cases are not the GB10, {inexact} are not the exact numbers'); sys.exit(bool(other))
