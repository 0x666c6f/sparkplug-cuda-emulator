"""check.py --inputs IN writes the name of the inputs, which numeric.cu makes itself. check.py FILE: the answers of numeric.cu against gb10.txt and the whole numbers of Python, which have no width. Prints each case with other answers than the GB10, and whether CUDA's own differ from the exact ones, which they do in six cases; a wrapped value is that of the exact one modulo 2^bits."""
import hashlib, pathlib, struct, sys
M = 0xFFFFFFFF; N = 16384
def mix(v): v ^= v >> 16; v = v * 0x85EBCA6B & M; v ^= v >> 13; v = v * 0xC2B2AE35 & M; return v ^ v >> 16
def operand(i, k, bits):
    r = mix((i * 2 + k + 0x9E3779B9) & M); ones = (1 << bits) - 1; near = (r >> 8 & 7) - 3; c = r & 7
    if c == 0: v = near
    elif c == 1: v = (ones >> 1) + near
    elif c == 2: v = ones + near
    elif c == 3: v = (1 << bits // 2) + near
    elif c == 4: v = (ones >> bits // 2) + near
    else:
        v = 0
        for j in range(4): v = v << 32 | mix((r + j * 0x1234567) & M)
        if c == 5: v &= ones >> (r >> 8) % bits
    return v & ones
def fit(v, t): bits, signed = t; v &= (1 << bits) - 1; return v - (1 << bits) if signed and v >> bits - 1 else v
def ends(t): return (-(1 << t[0] - 1), (1 << t[0] - 1) - 1) if t[1] else (0, (1 << t[0]) - 1)
def div(x, y): q = abs(x) // abs(y); return q if (x < 0) == (y < 0) else -q
OPS = [lambda x, y: x + y, lambda x, y: x - y, lambda x, y: x * y, div]
NAMES = 'add sub mul div'.split()
def cases():
    for b in (8, 16, 32, 64, 128):
        for s in (0, 1):
            for op in range(8): yield ('saturating_' if op > 3 else '') + NAMES[op % 4] + '_overflow ' + 'ui'[s] + str(b), (b, s), (b, s), (b, s), op % 4, op > 3
    u, i = 0, 1
    for r, a, b in (((32, u), (32, i), (32, i)), ((32, i), (32, u), (64, i)), ((64, u), (64, i), (32, u)), ((8, i), (64, u), (8, i)), ((64, i), (128, u), (128, i)), ((128, u), (64, i), (64, u))):
        for op in range(6): yield (NAMES + ['cast', 'saturating_cast'])[op] + ' ' + ' '.join('ui'[t[1]] + str(t[0]) for t in (r, a, b)), r, a, b, op, op == 5
HEAD = b'cuda-numeric-overflow 10 types 8 functions 6 mixed triples 16384 inputs\n'
if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(HEAD); sys.exit()
data = open(sys.argv[1], 'rb').read(); all_cases = list(cases()); assert len(data) == len(all_cases) * N * 24, len(data)
GOLD = [l.split(' ', 1)[0] for l in pathlib.Path(__file__).with_name('gb10.txt').read_text().splitlines()[1:]]
X = {t: ([fit(operand(i, 0, t[0]), t) for i in range(N)], [fit(operand(i, 1, t[0]), t) for i in range(N)]) for t in {c[k] for c in all_cases for k in (2, 3)}}
bad = overflowed = other = 0
for c, (name, r, a, b, op, saturates) in enumerate(all_cases):
    lo, hi = ends(r); wrong = []
    for i, w in enumerate(struct.iter_unpack('<QQII', data[c * N * 24:(c + 1) * N * 24])):
        x, y = X[a][0][i], X[b][1][i]
        v = x if op > 3 else OPS[op](x, y or (1 if op == 3 else 0))
        over = not lo <= v <= hi; overflowed += over
        want = (lo if v < 0 else hi) if over and saturates else fit(v, r)
        got = fit(w[0] | w[1] << 64, (128, 1))
        if got != fit(want, (128, 1)) or w[2] != over or w[3]: wrong.append((i, x, y, got, w[2], fit(want, (128, 1)), int(over)))
    if wrong: bad += 1
    if hashlib.sha256(data[c * N * 24:(c + 1) * N * 24]).hexdigest() != GOLD[c]: other += 1; print('not the GB10:', name, len(wrong), 'inexact, first', wrong[:1])
print(f'{len(all_cases)} cases, {len(all_cases) * N} answers, {overflowed} overflow, {other} cases are not the GB10, {bad} are not the exact numbers'); sys.exit(other > 0)
