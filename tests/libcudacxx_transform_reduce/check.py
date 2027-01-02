"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of reduce.cu to gb10.txt and to whole numbers. check.py --controls says in how many rows each wrong program must miss."""
import hashlib, pathlib, random, struct, sys
TYPES = 'u8 i8 u16 i16 u32 i32 u64 i64 u128 i128'.split(); FORMS = 'one-circle one-own one-wide two-own two-wide product product-wide'.split(); CASES = [(t, f) for t in TYPES for f in FORMS]; N = 528; SIZE = 1360; FAULTS = ('FAULT_REDUCE', 'FAULT_CHANGE', 'FAULT_INIT')
def rows(t, f):  # a number to start from, never 0, and two lists of 0 to 32 numbers. No product and no sum that C++ leaves undefined
    bits = int(t[1:]); signed = t[0] == 'i'; r = random.Random(f'transform reduce {t} {f}'); top = (1 << bits - signed) - 1; low = -top - 1 if signed else 0; plain = 'product' in f; small = signed and bits >= 32 and plain; out = []
    for i in range(N):
        n = i % 33; k = i // 33; pick = lambda a, b: r.randint(max(low, a), min(top, b))
        if k in (0, 1): init, v, w = -1 if signed else 1, [(top, low)[j % 2] for j in range(n)], [1] * n
        elif k in (2, 3): init, v, w = top, [((low, top, 1) if signed else (1, top))[j % (3 if signed else 2)] for j in range(n)], [1] * n
        elif k % 2: init, v, w = pick(-99, 99), [pick(-9, 9) for _ in range(n)], [pick(-9, 9) for _ in range(n)]
        elif small: h = 1 << (bits - 7) // 2; init, v, w = pick(-h, h), [pick(-h, h) for _ in range(n)], [pick(-h, h) for _ in range(n)]
        else: init, v, w = pick(low, top), [pick(low, top) for _ in range(n)], [pick(low, 32767 if plain and t == 'u16' else top) for _ in range(n)]
        if k in (1, 3): v, w = w, v
        if 'wide' in f: init = r.getrandbits(128 if bits > 32 else 64) | 1
        init = init or 1
        if plain and (signed or bits < 32):
            size = max(bits, 32); fits = lambda x: -(1 << size - 1) <= x < 1 << size - 1; assert all(fits(x * y) for x, y in zip(v, w)), (t, f, k)
            if small and f == 'product': assert all(fits(init + sum(x * y for x, y in zip(v[:j], w))) for j in range(n + 1)), (t, f, k)
        out.append((init, v, w))
    return out
def exact(t, f, init, v, w, fault=''):  # from the first number to the last
    bits = int(t[1:]); a = (1 << ((128 if bits > 32 else 64) if 'wide' in f else bits)) - 1; total = 0 if fault == 'FAULT_INIT' else init & a
    for x, y in zip(v, w):
        if 'product' in f: x *= y; x = x & (1 << bits) - 1 if t[0] == 'u' and bits >= 32 else x; total = total + x & a; continue
        if fault != 'FAULT_CHANGE': x = 7 * x + 1 + (11 * y if 'two' in f else 0)
        total = (total + x if fault == 'FAULT_REDUCE' else 3 * total + 5 * x if 'own' in f else total + x + total * x) & a
    return total.to_bytes(a.bit_length() // 8, 'little')
def row(t, init, v, w, result=b''):
    b = [b''.join((x & (1 << int(t[1:])) - 1).to_bytes(int(t[1:]) // 8, 'little') for x in q) for q in (v, w)]; return b''.join(b'\xC3' * 64 + x + b'\xC3' * (576 - len(x)) for x in b) + (init & (1 << 128) - 1).to_bytes(16, 'little') + struct.pack('<iiii', len(v), 0, 0, 0) + b'\xC3' * 16 + result + b'\xC3' * (32 - len(result))
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(b''.join(row(c[0], *x) for c in CASES for x in rows(*c))); sys.exit()
    if sys.argv[1] == '--controls': A = [(c, *x) for c in CASES for x in rows(*c)]; print(*[f'{k} {sum(exact(*c, *x) != exact(*c, *x, k) for c, *x in A)}' for k in FAULTS], 'of', len(A), ';', sum(not x[1] for c, *x in A), 'with no number;', sum(c[1] == 'product-wide' and c[0][0] == 'u' and any(p * q >> int(c[0][1:]) for p, q in zip(x[1], x[2])) and int(c[0][1:]) >= 32 for c, *x in A), 'where a product is cut before a wider total'); sys.exit()
    data = open(sys.argv[1], 'rb').read(); assert len(data) == len(CASES) * N * SIZE, len(data); g = pathlib.Path(__file__).with_name('gb10.txt'); gold = [l.split()[:2] for l in g.read_text().splitlines()[1:]] if g.exists() else None; other = wrong = empty = 0; lines = []
    for c, (t, f) in enumerate(CASES):
        part = data[c * N * SIZE:][:N * SIZE]; X = rows(t, f); given = hashlib.sha256(repr(X).encode()).hexdigest(); lines.append(f'{hashlib.sha256(part).hexdigest()} {given} {t} {f}'); assert not gold or gold[c][1] == given, 'other inputs than those of the GB10'
        miss = bool(gold) and gold[c][0] != lines[-1].split()[0]; other += miss; bad = [i for i, x in enumerate(X) if row(t, *x, exact(t, f, *x)) != part[i * SIZE:][:SIZE]]; wrong += len(bad); empty += sum(not X[i][1] for i in bad)
        if bad or miss: print(t, f, len(bad), 'of', N, 'not exact;', 'NOT the GB10' if miss else '')
    if '--digests' in sys.argv: g.write_text('# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 528 answers, and of the inputs, of each case\n' + '\n'.join(lines) + '\n')
    print(f'{len(CASES)} cases, {len(CASES) * N} rows: {other if gold else "?"} cases are not the GB10, {wrong} rows are not exact, {empty} of them with no number'); sys.exit(bool(other or wrong))
