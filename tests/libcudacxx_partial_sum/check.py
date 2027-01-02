"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of partial.cu to gb10.txt and to whole numbers."""
import hashlib, pathlib, random, struct, sys
TYPES = 'u8 i8 u16 i16 u32 i32 u64 i64 u128 i128'.split(); CASES = [(t, op) for t in TYPES for op in (False, True)]; N = 1056; SIZE = 656
def rows(t, op):  # 0 to 32 numbers. A signed type of 32 bits or more has numbers whose totals all fit, as another is undefined
    bits = int(t[1:]); signed = t[0] == 'i'; fit = signed and bits >= 32 and not op; r = random.Random(f'partial {t} {op}'); top = (1 << bits - signed) - 1; low = -top - 1 if signed else 0; out = []
    for i in range(N):
        n = i % 33; k = i // 33
        if k < 4: v = [((top, low), (low, top, 1), (top, 1 - top, -1) if signed else (top, 1), (low // 2, low - low // 2, top, 1))[k][j % (2, 3, 3 if signed else 2, 4)[k]] for j in range(n)]
        elif k % 2: v = [max(low, min(top, r.randint(-9, 9))) for _ in range(n)]
        elif fit: total = [0] + [r.randint(low // 2, top // 2) for _ in range(n)]; v = [b - a for a, b in zip(total, total[1:])]
        else: v = [r.randint(low, top) for _ in range(n)]
        if fit: assert all(low <= sum(v[:j + 1]) <= top and low <= v[j] <= top for j in range(n)), (t, k, v)
        out.append(v)
    return out
def exact(t, op, v):
    m = (1 << int(t[1:])) - 1; out = []
    for x in v: out.append((x if not out else 3 * out[-1] + 5 * x if op else out[-1] + x) & m)
    return out
def cell(t, v, back): n = int(t[1:]) // 8; b = b''.join((x & (1 << 8 * n) - 1).to_bytes(n, 'little') for x in v); return b'\xC3' * 64 + b + b'\xC3' * (576 - len(b)) + struct.pack('<ii', len(v), back) + b'\xC3' * 8
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(b''.join(cell(t, v, -1) for t, op in CASES for v in rows(t, op))); sys.exit()
    data = open(sys.argv[1], 'rb').read(); assert len(data) == len(CASES) * N * SIZE, len(data); g = pathlib.Path(__file__).with_name('gb10.txt'); gold = [l.split()[:2] for l in g.read_text().splitlines()[1:]] if g.exists() else None; other = wrong = must = 0; lines = []
    for c, (t, op) in enumerate(CASES):
        part = data[c * N * SIZE:][:N * SIZE]; X = rows(t, op); given = hashlib.sha256(repr(X).encode()).hexdigest(); lines.append(f'{hashlib.sha256(part).hexdigest()} {given} {t} {"operation" if op else "plus"}'); assert not gold or gold[c][1] == given, 'other inputs than those of the GB10'
        miss = bool(gold) and gold[c][0] != lines[-1].split()[0]; other += miss; w = [i for i, v in enumerate(X) if cell(t, exact(t, op, v), len(v)) != part[i * SIZE:][:SIZE]]; wrong += len(w)
        if w or miss: print(t, 'operation' if op else 'plus', len(w), 'of', N, 'not exact, the shortest of', min((len(X[i]) for i in w), default='-'), 'numbers;', 'NOT the GB10' if miss else '')
    if '--digests' in sys.argv: g.write_text('# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 1,056 answers, and of the inputs, of each case\n' + '\n'.join(lines) + '\n')
    print(f'{len(CASES)} cases, {len(CASES) * N} rows: {other if gold else "?"} cases are not the GB10, {wrong} rows are not exact'); sys.exit(bool(other or wrong))
