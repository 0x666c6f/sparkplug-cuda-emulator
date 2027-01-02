"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of overflow.cu to gb10.txt, to the text of CUDA's header, and to C++."""
import collections, hashlib, pathlib, random, struct, sys
TYPES = 'u8 i8 u16 i16 u32 i32 u64 i64 u128 i128'.split(); N = 2560; W = (1 << 128) - 1; OUT_OF_RANGE = 34; DIGITS = '0123456789abcdefghijklmnopqrstuvwxyz'
STOPS = [None, *b'/:@[`{ -+.', 0, 0x80, 0xFF, 'next']   # None: the end of the range, with digits behind it; next: the first digit that the base does not have
def ends(t): b = int(t[1:]); s = t[0] == 'i'; return (-(1 << b - 1) if s else 0), (1 << b - s) - 1
def text(v, b):
    s = ''
    while v: s = DIGITS[v % b] + s; v //= b
    return s or '0'
def digit(c, b): d = c - 48 if 48 <= c < 58 else c - 87 if 97 <= c < 123 else c - 55 if 65 <= c < 91 else 99; return d if d < b else None
def rows(t):  # every row has a number that does not fit
    lo, hi = ends(t); r = random.Random('overflow ' + t); out = []; before = [v for v in (77, 0, -1, lo, hi, hi // 3, hi - 1, lo + 1) if lo <= v <= hi]
    for i in range(N):
        b = 2 + i % 35; k = i // 35; neg = lo < 0 and k % 2; top = -lo if neg else hi
        v = top + 1 if k % 3 == 0 else r.randint(top + 1, max(top + 1, top * b)); more = (0, 0, 1, 2, 4)[r.randrange(5)]; s = text(v, b) + ''.join(r.choice(DIGITS[:b]) for _ in range(more))
        if r.random() < .2: s = '00'[:134 - len(s) - 1 if len(s) > 130 else 2] + s
        stop = STOPS[(i + k) % len(STOPS)]; s = ('-' * neg + (s.upper() if r.random() < .4 else s)).encode()
        if stop == 'next': stop = ord(DIGITS[b]) if b < 36 else ord('~')
        size = len(s) + (stop is not None) * 2; s += bytes([stop]) + b'1' if stop is not None else b''; assert size <= 144; out.append((before[(k + i) % len(before)], b, size, s + b'1' * (152 - len(s))))
    return out
def answers(t, before, b, size, raw):  # by CUDA's header, and by C++: the number after, the bytes consumed, ec
    lo, hi = ends(t); bits = int(t[1:]); s = raw[:size]; neg = lo < 0 and s[:1] == b'-'; at = neg; v = true = 0; over = False
    while at < len(s) and (d := digit(s[at], b)) is not None:
        true = true * b + d; at += 1
        if not over: n = (v * b + d) % (1 << bits); over = n < v; v = n
    top = -lo if neg else hi; assert true > top; bad = over or v > top
    return (before & W, at, OUT_OF_RANGE) if bad else ((-v if neg else v) & W, at, 0), (before & W, at, OUT_OF_RANGE)
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(b''.join((v & W).to_bytes(16, 'little') + struct.pack('<ii', b, n) + s for t in TYPES for v, b, n, s in rows(t))); sys.exit()
    data = open(sys.argv[1], 'rb').read(); assert len(data) == 10 * N * 32, len(data); g = pathlib.Path(__file__).with_name('gb10.txt'); gold = [l.split() for l in g.read_text().splitlines()[1:]] if g.exists() else None; other = wrong = missed = 0; lines = []
    for c, t in enumerate(TYPES):
        part = data[c * N * 32:][:N * 32]; X = rows(t); given = hashlib.sha256(repr(X).encode()).hexdigest(); lines.append(f'{hashlib.sha256(part).hexdigest()} {given} {t}'); assert not gold or gold[c][1] == given, 'other inputs than those of the GB10'
        got = [(a | h << 64, u, e, z) for a, h, u, e, z in struct.iter_unpack('<QQiiq', part)]; A = [answers(t, *x) for x in X]; w = [i for i in range(N) if (*A[i][0], 0) != got[i]]; late = [i for i in range(N) if A[i][0] != A[i][1]]; miss = bool(gold) and gold[c][0] != lines[-1].split()[0]; other += miss; wrong += len(w); missed += len(late)
        if w or miss: print(t, len(w), 'not as the header says', 'NOT the GB10' if miss else '', *(['first', X[w[0]][3][:X[w[0]][2]], 'base', X[w[0]][1], 'before', X[w[0]][0], 'got', got[w[0]][:3], 'want', A[w[0]][0]] if w else []))
        if '-v' in sys.argv: print(t, len(late), 'missed by CUDA;', collections.Counter('consumed all' if u == x[2] else 'stopped before a byte' for x, (_, u, _, _) in zip(X, got)))
    if '--digests' in sys.argv: g.write_text('# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,560 answers, and of the inputs, of each type\n' + '\n'.join(lines) + '\n')
    print(f'10 types, {10 * N} answers: {other if gold else "?"} types are not the GB10, {wrong} answers are not as the header says; CUDA misses the overflow in {missed}'); sys.exit(bool(other or wrong))
