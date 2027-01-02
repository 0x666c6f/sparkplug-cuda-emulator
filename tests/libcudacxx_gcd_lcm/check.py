"""check.py --inputs FILE writes the pairs. check.py FILE holds the answers of gcdlcm.cu to gb10.txt and to the whole numbers of Python."""
import hashlib, math, pathlib, random, struct, sys
N = 2048; W = (1 << 128) - 1; TYPES = 'u8 i8 u16 i16 u32 i32 u64 i64 u128 i128'.split(); CASES = [(f, a, b) for a in TYPES for b in TYPES for f in ('gcd', 'lcm')]
def ends(t): b = int(t[1:]); s = t[0] == 'i'; return (-(1 << b - 1) if s else 0), (1 << b - s) - 1
def common(a, b):  # the type of a ? a : b in C++
    if a == b: return a
    a, b = (t if int(t[1:]) >= 32 else 'i32' for t in (a, b)); return a if a == b else max((a, b), key=lambda t: (int(t[1:]), t[0] == 'u'))
def pairs(f, a, b):
    (al, ah), (bl, bh), (_, top) = ends(a), ends(b), ends(common(a, b)); r = random.Random(f'{f} {a} {b}'); fn = getattr(math, f)
    def edge(lo, hi): return [v for v in dict.fromkeys([0, 1, -1, 2, -2, 3, 4, -4, 6, -6, -7, 12, 64, -64, lo, lo + 1, lo // 2, hi, hi - 1, hi // 2, hi // 2 + 1]) if lo <= v <= hi]
    out = [(x, y) for x in edge(al, ah) for y in edge(bl, bh) if fn(x, y) <= top]; edges = len(out)
    while len(out) < N:  # a common factor g, of any size, and either sign
        size = lambda n: r.getrandbits(r.randint(1, max(1, n))); g = size(top.bit_length() // 2) or 1; x, y = ((g * size(max(1, h.bit_length() - g.bit_length()))) * (-1 if l and r.random() < .5 else 1) for l, h in ((al, ah), (bl, bh)))
        if al <= x <= ah and bl <= y <= bh and fn(x, y) <= top: out.append((x, y))
    return out, edges
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(b''.join(((v & W).to_bytes(16, 'little')) for c in CASES for p in pairs(*c)[0] for v in p)); sys.exit()
    data = open(sys.argv[1], 'rb').read(); size = N * 16; assert len(data) == 200 * size, len(data); g = pathlib.Path(__file__).with_name('gb10.txt'); other = wrong = 0; lines = []
    gold = [l.split() for l in g.read_text().splitlines()[1:]] if g.exists() else None
    for c, (f, a, b) in enumerate(CASES):
        part = data[c * size:][:size]; X, edges = pairs(f, a, b); given = hashlib.sha256(b''.join((v & W).to_bytes(16, 'little') for p in X for v in p)).hexdigest(); lines.append(f'{hashlib.sha256(part).hexdigest()} {given} {f} {a} {b}'); assert not gold or gold[c][1] == given, 'other inputs than those of the GB10'
        got = [l | h << 64 for l, h in struct.iter_unpack('<QQ', part)]; w = [i for i, x in enumerate(X) if getattr(math, f)(*x) != got[i]]; miss = bool(gold) and lines[-1].split()[0] != gold[c][0]; other += miss; wrong += bool(w)
        if w or miss: print(f, a, b, len(w), 'not exact', 'NOT the GB10' if miss else '', *(['first', *X[w[0]], 'got', hex(got[w[0]]), 'exact', getattr(math, f)(*X[w[0]])] if w else []))
    if sys.argv[2:] == ['--digests']: g.write_text('# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers, and of the inputs, of each case\n' + '\n'.join(lines) + '\n')
    print(f'200 cases, {200 * N} answers: {other if gold else "?"} cases are not the GB10, {wrong} are not exact'); sys.exit(bool(other or wrong))
