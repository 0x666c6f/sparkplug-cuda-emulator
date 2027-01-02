"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of iota.cu to gb10.txt and to numbers worked out here. check.py --controls says in how many rows each wrong program must miss."""
import hashlib, math, pathlib, random, struct, sys
N = 528; SIZE = 672; WHOLE = {'u8': ('u64', 'i8'), 'i8': ('u64', 'u8'), 'u16': ('u64', 'u8'), 'i16': ('u64', 'i8'), 'u32': ('u64', 'u16'), 'i32': ('u64', 'i16'), 'u64': ('u128', 'u32'), 'i64': ('u128', 'i32'), 'u128': ('u128', 'u64'), 'i128': ('u128', 'i64')}
CASES = [(t, v) for t, more in WHOLE.items() for v in (t, *more)] + [('f32', 'f32'), ('f64', 'f64'), ('f32', 'i32'), ('i32', 'f32'), ('f64', 'f32'), ('p', 'p')]
def f32(x): return struct.unpack('<f', struct.pack('<f', x))[0]   # a sum with 1 rounded to 53 bits and then to 24 is the one rounded once
def typed(t, x):
    if t[0] == 'f': return f32(x) if t == 'f32' else float(x)
    if t == 'p': return x
    b = int(t[1:]); x = int(x) & (1 << b) - 1; return x - (1 << b) if t[0] == 'i' and x >> b - 1 else x
def raw(t, x): return struct.pack('<q', x) if t == 'p' else struct.pack('<f' if t == 'f32' else '<d', x) if t[0] == 'f' else (x & (1 << int(t[1:])) - 1).to_bytes(int(t[1:]) // 8, 'little')
def rows(t, v):  # a start, never 0, and a count of 0 to 32
    r = random.Random(f'iota {t} {v}'); out = []
    for i in range(N):
        n = i % 33; k = i // 33
        if v == 'p': s = r.randint(1, 100000)
        elif v[0] == 'f':
            top = 2.0 ** (24 if v == 'f32' else 53); low = 2.0 ** (-149 if v == 'f32' else -1074)
            s = (top - 3, top - 1.5, top, -top - 2, -5.5, -3.0, 0.1, low, -low, 1 - low if v == 'f64' else -1.0, 2 * top + 2, -0.0, r.uniform(-99, 99), r.uniform(-1e6, 1e6), 1e30, math.inf)[k]
            if t == 'i32' and abs(s) > 1e9: s = 1000000.75
            s = typed(v, s)
        else:
            b = int(v[1:]); signed = v[0] == 'i'; top = (1 << b - signed) - 1; low = -top - 1 if signed else 0; edge = b >= 32 and signed
            s = (1, top - n, top - n // 2, top, low, low + 1, low + 2, -1, -5, top // 2, 7)[k] if k < 11 else r.randint(low, top)
            if edge: s = min(s, top - n)   # the number behind the last has to fit too
            if signed and t[0] in 'ui' and b < 32 and int(t[1:]) > b: s = min(s, top - n)   # nvcc's answer past the limit depends on -O: nvcc_increment.txt
            if (t, v) == ('f32', 'i32') and k in (5, 6): s = 16777216 - 5 * k
            s = typed(v, s) or 1
        out.append((s, n))
    return out
def exact(t, v, s, n, fault=''):
    out = []
    for _ in range(n):
        if fault == 'FAULT_FIRST': s = typed(v, s + 1)
        out.append(typed(t, s)); s = s if fault == 'FAULT_FIRST' else typed(v, s + (2 if fault == 'FAULT_STEP' else 1))
    return [raw(t, x) for x in out]
def row(t, v, s, n, out=()): b = b''.join(out); s = raw(v, s); return b'\xC3' * 64 + b + b'\xC3' * (576 - len(b)) + s + b'\xC3' * (16 - len(s)) + struct.pack('<iiii', n, 0, 0, 0)
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(b''.join(row(*c, *x) for c in CASES for x in rows(*c))); sys.exit()
    if sys.argv[1] == '--controls':
        A = [(*c, *x) for c in CASES for x in rows(*c)]; print(*[f'{k} {sum(exact(*a) != exact(*a, k) for a in A)}' for k in ('FAULT_STEP', 'FAULT_FIRST')], 'of', len(A), ';', sum(a[3] == 0 for a in A), 'empty;', sum(a[1][0] in 'ui' and a[3] and typed(a[1], a[2] + a[3] - 1) < a[2] for a in A), 'wrap;', sum(a[1][0] == 'f' and a[3] > 1 and (q := exact(*a))[-1] == q[-2] and a[0][0] == 'f' for a in A), 'stand still'); sys.exit()
    data = open(sys.argv[1], 'rb').read(); assert len(data) == len(CASES) * N * SIZE, len(data); g = pathlib.Path(__file__).with_name('gb10.txt'); gold = [l.split()[:2] for l in g.read_text().splitlines()[1:]] if g.exists() else None; other = wrong = empty = 0; lines = []
    for c, (t, v) in enumerate(CASES):
        part = data[c * N * SIZE:][:N * SIZE]; X = rows(t, v); given = hashlib.sha256(repr(X).encode()).hexdigest(); lines.append(f'{hashlib.sha256(part).hexdigest()} {given} {t} from {v}'); assert not gold or gold[c][1] == given, 'other inputs than those of the GB10'
        miss = bool(gold) and gold[c][0] != lines[-1].split()[0]; other += miss; bad = [i for i, x in enumerate(X) if row(t, v, *x, exact(t, v, *x)) != part[i * SIZE:][:SIZE]]; wrong += len(bad); empty += sum(not X[i][1] for i in bad)
        if bad or miss: print(t, 'from', v, len(bad), 'of', N, 'not exact;', 'NOT the GB10' if miss else '', 'first', X[bad[0]] if bad else '')
    if '--digests' in sys.argv: g.write_text('# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 528 answers, and of the inputs, of each pair\n' + '\n'.join(lines) + '\n')
    print(f'{len(CASES)} pairs, {len(CASES) * N} rows: {other if gold else "?"} pairs are not the GB10, {wrong} rows are not exact, {empty} of them empty'); sys.exit(bool(other or wrong))
