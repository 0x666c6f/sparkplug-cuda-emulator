"""check.py --inputs FILE writes the inputs. check.py FILE holds the answers of charconv.cu to gb10.txt, and to the text of CUDA's header in Python; for from_chars it also counts where that is not what C++ asks for."""
import collections, hashlib, pathlib, platform, random, struct, sys
N = 2560; W = (1 << 128) - 1; TYPES = 'u8 i8 u16 i16 u32 i32 u64 i64 u128 i128 char'.split(); CASES = [(f, t) for t in TYPES + ['schar'] for f in ('to', 'from')]; DIGITS = '0123456789abcdefghijklmnopqrstuvwxyz'
TOO_LARGE, OUT_OF_RANGE, INVALID = 75, 34, 22
def ends(t):
    if t == 'char': return 0, 127   # signed or not is the host's choice: only what is the same for both
    b = int(t[1:]); s = t[0] == 'i'; return (-(1 << b - 1) if s else 0), (1 << b - s) - 1
def text(v, base):
    s = ''; v = abs(v)
    while True:
        s = DIGITS[v % base] + s; v //= base
        if not v: return s
# char is unsigned on AArch64, as on the GB10, and signed on x86-64. The last two cases run signed char on the inputs of char: where
# char is signed, its answers have to be those, byte for byte.
CHAR_SIGNED = platform.machine() in ('x86_64', 'AMD64', 'i386', 'i686')
def inputs(f, t):
    if t == 'schar': t = 'char'
    lo, hi = ends(t); r = random.Random(f'{f} {t}'); rows = []; clip = lambda v: min(max(v, lo), hi)
    def number(b):
        if r.random() < .5: p = b ** r.randrange(0, len(text(hi, b))) + r.choice((-1, 0, 1)); return clip(p if r.random() < .5 or not lo else -p)
        return clip(r.getrandbits(r.randint(1, max(1, hi.bit_length()))) * (-1 if lo and r.random() < .5 else 1))
    for i in range(N):
        b = 2 + i % 35; k = i // 35
        if f == 'to':
            v = (0, 1, lo, hi, clip(-1), lo, hi)[k] if k < 7 else number(b); n = len(text(v, b)) + (v < 0); rows.append((v, b, max(0, n + (0, 0, 0, 0, 0, -1, -1)[k] if k < 7 else r.choice((n, n, n + 1, n + 5, n - 1, n - 2, 1, 0))), b'\xC3' * 152)); continue
        s = lambda v: ('-' if v < 0 else '') + text(v, b); v = number(b); over = t != 'char'; long = ''.join(r.choice(DIGITS[:b]) for _ in range(r.randint(1, len(text(hi, b)) + 3)))
        full = (s(lo), s(hi), s(hi + 1) if over else '', s(lo - 1) if over else '', '', '-', '--1', '+1', ' 1', '0', '-0', '1-')[k] if k < 12 else r.choice((s(v), s(v), s(v) + r.choice('/:@[`{ .\x80\xff\0') + '1', '0' * r.randint(1, 4) + s(abs(v)), s(v) + (DIGITS[b] if b < 36 else '~') + '1', long if over else s(v), '-' + long if over else s(v)))
        if t == 'char' and full[:1] == '-': full = full[1:]
        size = len(full) if r.random() < .85 else r.randint(0, len(full)); raw = full.encode('latin-1')[:136]; raw = raw.upper() if r.random() < .3 else bytes(c - 32 if 97 <= c < 123 and r.random() < .5 else c for c in raw) if r.random() < .3 else raw; rows.append((clip(77), b, min(size, len(raw)), b'11111111' + raw + b'1' * (144 - len(raw))))
    return rows
def digit(c, b):
    d = c - 48 if 48 <= c < 58 else c - 87 if 97 <= c < 123 else c - 55 if 65 <= c < 91 else 99; return d if d < b else None
def cuda(f, t, v, base, size, raw):  # value, ptr, ec, text: what the header does
    if t == 'schar' or (t == 'char' and CHAR_SIGNED): t = 'i8'
    lo, hi = ends(t); keep = int.from_bytes(b'\xC3' * 16, 'little')
    if f == 'to':
        out = bytearray(b'\xC3' * 152); at = 8; end = 8 + size
        if v < 0 and at < end: out[at] = 45; at += 1
        s = text(v, base).encode()
        if len(s) > end - at: return keep, size, TOO_LARGE, bytes(out), None
        out[at:at + len(s)] = s; return keep, at + len(s) - 8, 0, bytes(out), None
    bits = 8 if t == 'char' else int(t[1:]); d = raw[8:8 + size]; neg = t[0] == 'i' and d[:1] == b'-'; at = neg; value = true = 0; over = False
    while at < len(d) and (x := digit(d[at], base)) is not None:
        true = true * base + x; at += 1
        if not over: new = (value * base + x) % (1 << bits); over = new < value; value = new
    top = 255 if t == 'char' else -lo if neg else hi; none = at == neg
    ec = OUT_OF_RANGE if over else INVALID if none else OUT_OF_RANGE if value > top else 0; right = (v, INVALID) if none else (v, OUT_OF_RANGE) if true > top else (-true if neg else true, 0)
    return ((-value if neg else value) if ec == 0 else v) & W, 0 if ec == INVALID else at, ec, b'\xC3' * 152, (right[0] & W, right[1])
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(b''.join((v & W).to_bytes(16, 'little') + struct.pack('<ii', b, n) + s for c in CASES for v, b, n, s in inputs(*c))); sys.exit()
    data = open(sys.argv[1], 'rb').read(); size = N * 176; assert len(data) == len(CASES) * size, len(data); g = pathlib.Path(__file__).with_name('gb10.txt'); other = wrong = cpp = 0; lines = []
    gold = [l.split() for l in g.read_text().splitlines()[1:]] if g.exists() else None; codes = collections.Counter()
    for c, (f, t) in enumerate(CASES):
        part = data[c * size:][:size]; X = inputs(f, t); given = hashlib.sha256(repr(X).encode()).hexdigest(); lines.append(f'{hashlib.sha256(part).hexdigest()} {given} {f}_chars {t}'); assert not gold or gold[c][1] == given, 'other inputs than those of the GB10'
        w = []; std = []
        for i, x in enumerate(X):
            row = part[i * 176:][:176]; got = (int.from_bytes(row[:16], 'little'), *struct.unpack('<ii', row[16:24]), row[24:]); *want, right = cuda(f, t, *x); codes[f, got[2]] += 1
            if got != tuple(want): w.append((x, got, want))
            if right and right != (got[0], got[2]): std.append((x[3][8:8 + x[2]], x[1], got[0], got[2], right))
        if t == 'char' and CHAR_SIGNED:  # signed char: the same bytes as the case of signed char, which is held to the GB10 below
            miss = part != data[CASES.index((f, 'schar')) * size:][:size]
        else:
            miss = bool(gold) and lines[-1].split()[0] != gold[c][0]
        other += miss; wrong += bool(w); cpp += len(std)
        if w or miss: print(f'{f}_chars', t, len(w), 'not as the header says', 'NOT the GB10' if miss else '', *(['first', w[0][0][:3], w[0][0][3][8:8 + w[0][0][2]] if f == 'from' else '', 'got', w[0][1][:3], 'want', w[0][2][:3]] if w else []))
        if std and '-v' in sys.argv: print(f'{f}_chars', t, len(std), 'not as C++ asks:', min(std, key=lambda s: (s[1] != 10, len(s[0]))))
    if '--digests' in sys.argv: g.write_text('# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,560 answers, and of the inputs, of each case\n' + '\n'.join(lines) + '\n')
    print(f'{len(CASES)} cases, {len(CASES) * N} answers (char {"signed" if CHAR_SIGNED else "unsigned"}): {other if gold else "?"} cases are not the GB10, {wrong} are not as the header says; {cpp} answers of from_chars are not as C++ asks', dict(codes)); sys.exit(bool(other or wrong))
