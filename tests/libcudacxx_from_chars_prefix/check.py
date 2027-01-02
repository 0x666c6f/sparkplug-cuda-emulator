"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of prefix.cu to gb10.txt and to what C++ asks: no prefix is known, digits alone count."""
import hashlib, pathlib, platform, struct, sys
# char is unsigned on AArch64, as on the GB10, and signed on x86-64: where it is signed, its answers have to be those of int8_t, byte for byte.
CHAR_SIGNED = platform.machine() in ('x86_64', 'AMD64', 'i386', 'i686')
TYPES = 'u8 i8 u16 i16 u32 i32 u64 i64 u128 i128 char'.split(); W = (1 << 128) - 1; OUT_OF_RANGE, INVALID = 34, 22
PREFIX = ('', '0', '00', '0x', '0X', '0b', '0B', '0o', '0O', 'x', 'b', '0x0x', '0_', '#', '$'); BODY = ('', '1', '10', '1f', '1F', '7', '9', 'g', '-1', ' 1')
def rows():  # each prefix and body with each sign, whole; the bytes behind the end are digits, to show that they are left alone
    seen = dict.fromkeys((b, (s + p + n).encode()) for b in range(2, 37) for s in ('', '-', '+', ' ', '--') for p in PREFIX for n in BODY); return list(seen)
def digit(c, b): d = c - 48 if 48 <= c < 58 else c - 87 if 97 <= c < 123 else c - 55 if 65 <= c < 91 else 99; return d if d < b else None
def exact(t, base, s):  # the number, the bytes consumed, ec; for char only what is the same with and without a sign
    signed = t[0] == 'i'; bits = 8 if t == 'char' else int(t[1:]); neg = signed and s[:1] == b'-'; at = neg; v = 0
    if t == 'char' and s[:1] == b'-': return None
    while at < len(s) and (d := digit(s[at], base)) is not None: v = v * base + d; at += 1
    if at == neg: return 77, 0, INVALID
    if t == 'char' and v > 127: return None
    return (77, at, OUT_OF_RANGE) if v > ((1 << bits - 1) - (not neg) if signed else (1 << bits) - 1) else ((-v if neg else v) & W, at, 0)
if __name__ == '__main__':
    R = rows(); n = len(R)
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(b''.join(struct.pack('<ii', b, len(s)) + s + b'1' * (24 - len(s)) for b, s in R)); sys.exit()
    data = open(sys.argv[1], 'rb').read(); assert len(data) == 11 * n * 32, (len(data), n); g = pathlib.Path(__file__).with_name('gb10.txt'); gold = [l.split() for l in g.read_text().splitlines() if l[:1] != '#'] if g.exists() else None; other = wrong = missed = 0; lines = []; own = {16: b'0x', 2: b'0b', 8: b'0o'}
    for c, t in enumerate(TYPES):
        part = data[c * n * 32:][:n * 32]; got = [(lo | hi << 64, u, e, z) for lo, hi, u, e, z in struct.iter_unpack('<QQiiq', part)]; lines.append(f'{hashlib.sha256(part).hexdigest()} {t}'); miss = (part != data[TYPES.index('i8') * n * 32:][:n * 32]) if t == 'char' and CHAR_SIGNED else bool(gold) and gold[c][0] != lines[-1].split()[0]; other += miss
        w = [i for i, (b, s) in enumerate(R) if (x := exact(t, b, s)) and (*x, 0) != got[i]]; late = [i for i in w if exact(t, *R[i])[1:] == (got[i][1], OUT_OF_RANGE) and got[i][2] == 0]; missed += len(late); w = [i for i in w if i not in late]; wrong += len(w); p = sum(own.get(R[i][0]) == R[i][1][:2].lower() for i in w); none = sum(exact(t, *R[i])[2] == INVALID for i in w)
        if w or miss: print(t, len(w), 'not as C++ asks,', p, 'of them with the prefix of the base,', none, 'without a number;', 'NOT the GB10' if miss else '', *(['first', R[w[0]], 'got', got[w[0]][:3], 'want', exact(t, *R[w[0]])] if w else []))
        if t == 'i32': table = [f'# from_chars("{s.decode()}", int = 77, base {b}): number {got[i][0] if got[i][0] < 1 << 127 else got[i][0] - (1 << 128)}, consumed {got[i][1]}, ec {got[i][2]}' for i, (b, s) in enumerate(R) if (b, s) in {(16, b'0x1f'), (16, b'0X1F'), (16, b'-0x1f'), (16, b'0b1'), (16, b'0x'), (16, b'x1'), (2, b'0b10'), (2, b'b1'), (8, b'0o7'), (8, b'07'), (8, b'09'), (10, b'0x1f'), (36, b'0x1f'), (16, b'+1f'), (16, b'--1'), (16, b''), (16, b'-'), (16, b' 1')}]
    if '--digests' in sys.argv: g.write_text('# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the answers of each type; and some of them\n' + '\n'.join(table + lines) + '\n')
    print(f'11 types, {n} rows, {11 * n} answers (char {"signed" if CHAR_SIGNED else "unsigned"}): {other if gold else "?"} types are not the GB10, {wrong} answers are not as C++ asks, beside {missed} with an overflow that CUDA misses'); sys.exit(bool(other or wrong))
