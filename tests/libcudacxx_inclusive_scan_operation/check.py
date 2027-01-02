"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of scan.cu to gb10.txt and to whole numbers. check.py --controls says in how many rows each wrong program must miss."""
import hashlib, pathlib, random, struct, sys
TYPES = 'u8 i8 u16 i16 u32 i32 u64 i64 u128 i128'.split(); FORMS = 'own fold'.split(); CASES = [(t, f) for t in TYPES for f in FORMS]; N = 1056; SIZE = 672
def rows(t, f):  # 0 to 32 numbers, and 0 for the 16 bytes that are not used. Both operations wrap, so every number is defined
    bits = int(t[1:]); signed = t[0] == 'i'; r = random.Random(f'operation {t} {f}'); top = (1 << bits - signed) - 1; low = -top - 1 if signed else 0
    return [(0, [(top, low)[(j + i // 33) % 2] if i < 66 else max(low, min(top, r.randint(-9, 9))) if i // 33 % 2 else r.randint(low, top) for j in range(i % 33)]) for i in range(N)]
def exact(t, f, init, v, fault=''):  # the first number stays; then the operation, with the total in the type of the numbers
    n = int(t[1:]); m = (1 << n) - 1; bits = (128 if n > 32 else 64) if f == 'fold' else n; a = (1 << bits) - 1; low = (1 << n - 1) if t[0] == 'i' else m + 1; out = []; total = 0 if fault == 'FAULT_ZERO' else None
    for x in v:
        if total is None: total = x
        elif fault == 'FAULT_PLUS': total += x
        else:
            total = 3 * total + 5 * x & a
            if f == 'fold': total ^= total >> bits // 2
        total &= m; out.append(total); total -= (m + 1) * (total >= low)
    return out
def cell(t, init, v, n, back): b = b''.join((x & (1 << int(t[1:])) - 1).to_bytes(int(t[1:]) // 8, 'little') for x in v); return b'\xC3' * 64 + b + b'\xC3' * (576 - len(b)) + (init & (1 << 128) - 1).to_bytes(16, 'little') + struct.pack('<ii', n, back) + b'\xC3' * 8
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(b''.join(cell(*c[:1], init, v, len(v), -1) for c in CASES for init, v in rows(*c))); sys.exit()
    if sys.argv[1] == '--controls': A = [(c, *x) for c in CASES for x in rows(*c)]; print(*[f'{k} {sum(exact(*c, i, v) != exact(*c, i, v, k) for c, i, v in A)}' for k in ('FAULT_PLUS', 'FAULT_ZERO')], 'of', len(A)); sys.exit()
    data = open(sys.argv[1], 'rb').read(); assert len(data) == len(CASES) * N * SIZE, len(data); g = pathlib.Path(__file__).with_name('gb10.txt'); gold = [l.split()[:2] for l in g.read_text().splitlines()[1:]] if g.exists() else None; other = wrong = 0; lines = []
    for c, (t, f) in enumerate(CASES):
        part = data[c * N * SIZE:][:N * SIZE]; X = rows(t, f); given = hashlib.sha256(repr(X).encode()).hexdigest(); lines.append(f'{hashlib.sha256(part).hexdigest()} {given} {t} {f}'); assert not gold or gold[c][1] == given, 'other inputs than those of the GB10'
        miss = bool(gold) and gold[c][0] != lines[-1].split()[0]; other += miss; w = [i for i, (init, v) in enumerate(X) if cell(t, init, exact(t, f, init, v), len(v), len(v)) != part[i * SIZE:][:SIZE]]; wrong += len(w)
        if w or miss: print(t, f, len(w), 'of', N, 'not exact, the shortest of', min((len(X[i][1]) for i in w), default='-'), 'numbers;', 'NOT the GB10' if miss else '')
    if '--digests' in sys.argv: g.write_text('# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 1,056 answers, and of the inputs, of each case\n' + '\n'.join(lines) + '\n')
    print(f'{len(CASES)} cases, {len(CASES) * N} rows: {other if gold else "?"} cases are not the GB10, {wrong} rows are not exact'); sys.exit(bool(other or wrong))
