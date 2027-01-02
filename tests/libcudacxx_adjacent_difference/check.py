"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of adjacent.cu to gb10.txt and to whole numbers."""
import hashlib, pathlib, random, struct, sys
TYPES = 'u8 i8 u16 i16 u32 i32 u64 i64 u128 i128'.split(); CASES = [(t, op) for t in TYPES for op in (False, True)]; N = 1056; SIZE = 656
def rows(t, op):  # 0 to 32 numbers. A signed type of 32 bits or more has numbers whose difference fits, as another is undefined
    bits = int(t[1:]); signed = t[0] == 'i'; half = signed and bits >= 32 and not op; r = random.Random(f'adjacent {t} {op}'); top = (1 << bits - signed - half) - 1; low = -top - 1 if signed else 0; out = []
    for i in range(N):
        n = i % 33; k = i // 33
        v = [(top, low)[(j + k) % 2] if k < 2 else (low + j if k == 2 else top - j if k == 3 else r.randint(low, top) if k % 2 else max(low, min(top, r.randint(-9, 9)))) for j in range(n)]
        out.append(v)
    return out
def exact(t, op, v): m = (1 << int(t[1:])) - 1; return [(x if i == 0 else 3 * x + 5 * v[i - 1] if op else x - v[i - 1]) & m for i, x in enumerate(v)]
def cell(t, v, back): n = int(t[1:]) // 8; b = b''.join((x & (1 << 8 * n) - 1).to_bytes(n, 'little') for x in v); return b'\xC3' * 64 + b + b'\xC3' * (576 - len(b)) + struct.pack('<ii', len(v), back) + b'\xC3' * 8
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(b''.join(cell(t, v, -1) for t, op in CASES for v in rows(t, op))); sys.exit()
    data = open(sys.argv[1], 'rb').read(); assert len(data) == len(CASES) * N * SIZE, len(data); g = pathlib.Path(__file__).with_name('gb10.txt'); gold = [l.split()[:2] for l in g.read_text().splitlines()[1:]] if g.exists() else None; other = wrong = must = 0; lines = []
    for c, (t, op) in enumerate(CASES):
        part = data[c * N * SIZE:][:N * SIZE]; X = rows(t, op); given = hashlib.sha256(repr(X).encode()).hexdigest(); lines.append(f'{hashlib.sha256(part).hexdigest()} {given} {t} {"operation" if op else "minus"}'); assert not gold or gold[c][1] == given, 'other inputs than those of the GB10'
        miss = bool(gold) and gold[c][0] != lines[-1].split()[0]; other += miss; w = [i for i, v in enumerate(X) if cell(t, exact(t, op, v), len(v)) != part[i * SIZE:][:SIZE]]; wrong += len(w)
        if w or miss: print(t, 'operation' if op else 'minus', len(w), 'of', N, 'not exact, the shortest of', min((len(X[i]) for i in w), default='-'), 'numbers;', 'NOT the GB10' if miss else '')
    if '--digests' in sys.argv: g.write_text('# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 1,056 answers, and of the inputs, of each case\n' + '\n'.join(lines) + '\n')
    print(f'{len(CASES)} cases, {len(CASES) * N} rows: {other if gold else "?"} cases are not the GB10, {wrong} rows are not exact'); sys.exit(bool(other or wrong))
