"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of scan.cu to gb10.txt and to whole numbers. check.py --controls says in how many rows each wrong program must miss."""
import hashlib, pathlib, random, struct, sys
TYPES = 'u8 i8 u16 i16 u32 i32 u64 i64 u128 i128'.split(); FORMS = 'plus own wide none'.split(); CASES = [(t, f) for t in TYPES for f in FORMS]; N = 1056; SIZE = 672
def rows(t, f):  # a number to start from and 0 to 32 numbers. Where the sum of a signed type of 32 bits or more could be undefined all totals fit
    bits = int(t[1:]); signed = t[0] == 'i'; fit = signed and bits >= 32 and f in ('plus', 'none'); r = random.Random(f'scan {t} {f}'); top = (1 << bits - signed) - 1; low = -top - 1 if signed else 0; out = []
    for i in range(N):
        n = i % 33; k = i // 33
        if k == 0: init, v = 0, [(top, low)[j % 2] for j in range(n)]
        elif k == 1: init, v = top, [((low, top, 1) if signed else (1, top))[j % (3 if signed else 2)] for j in range(n)]
        elif k == 2: init, v = low, [((top, 1 - top, top - 1) if signed else (top, 1, 1))[j % 3] if j < 3 else 0 for j in range(n)]
        elif k % 2: init, v = max(low, r.randint(-99, 99)), [max(low, min(top, r.randint(-9, 9))) for _ in range(n)]
        elif fit: total = [r.randint(low // 2, top // 2) for _ in range(n + 1)]; init = total[0]; v = [b - a for a, b in zip(total, total[1:])]
        else: init, v = r.randint(low, top), [r.randint(low, top) for _ in range(n)]
        if f == 'none': init = 0; v = [0 if fit and k == 2 else x for x in v]
        elif f == 'wide': init = r.getrandbits(128 if bits > 32 else 64)
        if fit: assert all(low <= init + sum(v[:j + 1]) <= top and low <= v[j] <= top for j in range(n)), (t, f, k, init, v)
        out.append((init, v))
    return out
def exact(t, f, init, v, wide=True):
    m = (1 << int(t[1:])) - 1; bits = (128 if int(t[1:]) > 32 else 64) if f == 'wide' else int(t[1:]); a = (1 << bits) - 1; hold = a if wide else m; total = init & hold; out = []
    if not wide and t[0] == 'i' and total >> int(t[1:]) - 1: total |= a & ~m
    for x in v:
        total = total + x if f in ('plus', 'none') else 3 * total + 5 * (x & a); total &= a
        if f == 'wide': total ^= total >> bits // 2
        out.append(total & m)
        if not wide: total &= m; total |= a & ~m if t[0] == 'i' and total >> int(t[1:]) - 1 else 0
    return out
def cell(t, init, v, n, back): b = b''.join((x & (1 << int(t[1:])) - 1).to_bytes(int(t[1:]) // 8, 'little') for x in v); return b'\xC3' * 64 + b + b'\xC3' * (576 - len(b)) + (init & (1 << 128) - 1).to_bytes(16, 'little') + struct.pack('<ii', n, back) + b'\xC3' * 8
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(b''.join(cell(*c[:1], init, v, len(v), -1) for c in CASES for init, v in rows(*c))); sys.exit()
    if sys.argv[1] == '--controls': A = [(c, *x) for c in CASES for x in rows(*c)]; print('FAULT_INIT', sum(exact(*c, i, v) != exact(*c, 0, v) for c, i, v in A), 'FAULT_NARROW', sum(c[1] == 'wide' and exact(*c, i, v) != exact(*c, i, v, False) for c, i, v in A), 'of', len(A)); sys.exit()
    data = open(sys.argv[1], 'rb').read(); assert len(data) == len(CASES) * N * SIZE, len(data); g = pathlib.Path(__file__).with_name('gb10.txt'); gold = [l.split()[:2] for l in g.read_text().splitlines()[1:]] if g.exists() else None; other = wrong = 0; lines = []
    for c, (t, f) in enumerate(CASES):
        part = data[c * N * SIZE:][:N * SIZE]; X = rows(t, f); given = hashlib.sha256(repr(X).encode()).hexdigest(); lines.append(f'{hashlib.sha256(part).hexdigest()} {given} {t} {f}'); assert not gold or gold[c][1] == given, 'other inputs than those of the GB10'
        miss = bool(gold) and gold[c][0] != lines[-1].split()[0]; other += miss; w = [i for i, (init, v) in enumerate(X) if cell(t, init, exact(t, f, init, v), len(v), len(v)) != part[i * SIZE:][:SIZE]]; wrong += len(w)
        if w or miss: print(t, f, len(w), 'of', N, 'not exact, the shortest of', min((len(X[i][1]) for i in w), default='-'), 'numbers;', 'NOT the GB10' if miss else '')
    if '--digests' in sys.argv: g.write_text('# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 1,056 answers, and of the inputs, of each case\n' + '\n'.join(lines) + '\n')
    print(f'{len(CASES)} cases, {len(CASES) * N} rows: {other if gold else "?"} cases are not the GB10, {wrong} rows are not exact'); sys.exit(bool(other or wrong))
