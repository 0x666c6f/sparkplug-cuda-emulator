"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of reduce.cu to gb10.txt and to whole numbers. check.py --controls says in how many rows each wrong program must miss."""
import hashlib, pathlib, random, struct, sys
TYPES = 'u8 i8 u16 i16 u32 i32 u64 i64 u128 i128'.split(); FORMS = 'circle own wide plus plus-wide none'.split(); CASES = [(t, f) for t in TYPES for f in FORMS]; N = 528; SIZE = 720
def rows(t, f):  # a number to start from, never 0, and 0 to 32 numbers. Where the sum of a signed type of 32 bits or more could be undefined all totals fit
    bits = int(t[1:]); signed = t[0] == 'i'; fit = signed and bits >= 32 and f in ('plus', 'none'); r = random.Random(f'reduce {t} {f}'); top = (1 << bits - signed) - 1; low = -top - 1 if signed else 0; out = []
    for i in range(N):
        n = i % 33; k = i // 33
        if k == 0: init, v = -1 if signed else 1, [(top, low)[j % 2] for j in range(n)]
        elif k == 1: init, v = top, [((low, top, 1) if signed else (1, top))[j % (3 if signed else 2)] for j in range(n)]
        elif k % 2: init, v = max(low, r.choice((-1, 1)) * r.randint(1, 99)) or 1, [max(low, min(top, r.randint(-9, 9))) for _ in range(n)]
        elif fit: total = [r.randint(low // 2, top // 2) for _ in range(n + 1)]; init = total[0]; v = [b - a for a, b in zip(total, total[1:])]
        else: init, v = r.randint(low, top), [r.randint(low, top) for _ in range(n)]
        if f in ('wide', 'plus-wide'): init = r.getrandbits(128 if bits > 32 else 64) | 1
        init = init or 1
        if f == 'none' and fit:
            total = [0]
            for x in v: total.append(total[-1] + x if low <= total[-1] + x <= top else total[-1])
            v = [b - a for a, b in zip(total, total[1:])]
        if fit: s = 0 if f == 'none' else init; assert all(low <= s + sum(v[:j + 1]) <= top and low <= v[j] <= top for j in range(n)), (t, f, k)
        out.append((init, v))
    return out
def exact(t, f, init, v, fault=''):  # from the first number to the last
    a = (1 << ((128 if int(t[1:]) > 32 else 64) if 'wide' in f else int(t[1:]))) - 1; total = 0 if f == 'none' or fault == 'FAULT_INIT' else init & a
    for x in v: total = (total + x if 'plus' in f or f == 'none' or fault == 'FAULT_PLUS' else 3 * total + 5 * x if f == 'own' else total + x + total * x) & a
    return total.to_bytes(a.bit_length() // 8, 'little')
def row(t, init, v, result=b''): b = b''.join((x & (1 << int(t[1:])) - 1).to_bytes(int(t[1:]) // 8, 'little') for x in v); return b'\xC3' * 64 + b + b'\xC3' * (576 - len(b)) + (init & (1 << 128) - 1).to_bytes(16, 'little') + struct.pack('<iiii', len(v), 0, 0, 0) + b'\xC3' * 16 + result + b'\xC3' * (32 - len(result))
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(b''.join(row(c[0], *x) for c in CASES for x in rows(*c))); sys.exit()
    if sys.argv[1] == '--controls': A = [(c, *x) for c in CASES for x in rows(*c)]; print(*[f'{k} {sum(exact(*c, i, v) != exact(*c, i, v, k) for c, i, v in A)}' for k in ('FAULT_PLUS', 'FAULT_INIT')], 'of', len(A), ';', sum(not v for _, _, v in A), 'with no number'); sys.exit()
    data = open(sys.argv[1], 'rb').read(); assert len(data) == len(CASES) * N * SIZE, len(data); g = pathlib.Path(__file__).with_name('gb10.txt'); gold = [l.split()[:2] for l in g.read_text().splitlines()[1:]] if g.exists() else None; other = wrong = empty = 0; lines = []
    for c, (t, f) in enumerate(CASES):
        part = data[c * N * SIZE:][:N * SIZE]; X = rows(t, f); given = hashlib.sha256(repr(X).encode()).hexdigest(); lines.append(f'{hashlib.sha256(part).hexdigest()} {given} {t} {f}'); assert not gold or gold[c][1] == given, 'other inputs than those of the GB10'
        miss = bool(gold) and gold[c][0] != lines[-1].split()[0]; other += miss; w = [i for i, (init, v) in enumerate(X) if row(t, init, v, exact(t, f, init, v)) != part[i * SIZE:][:SIZE]]; wrong += len(w); empty += sum(not X[i][1] for i in w)
        if w or miss: print(t, f, len(w), 'of', N, 'not exact;', 'NOT the GB10' if miss else '')
    if '--digests' in sys.argv: g.write_text('# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 528 answers, and of the inputs, of each case\n' + '\n'.join(lines) + '\n')
    print(f'{len(CASES)} cases, {len(CASES) * N} rows: {other if gold else "?"} cases are not the GB10, {wrong} rows are not exact, {empty} of them with no number'); sys.exit(bool(other or wrong))
