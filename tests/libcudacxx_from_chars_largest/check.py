"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of largest.cu to gb10.txt and to what C++ asks."""
import hashlib, pathlib, struct, sys
BITS = (8, 16, 32, 64, 128); OUT_OF_RANGE = 34; DIGITS = '0123456789abcdefghijklmnopqrstuvwxyz'
STOPS = (None, *b'/:@[`{ -+.', 0, 0x80, 0xFF, 'next')   # None: the end of the range, with digits behind it; next: the first digit that the base does not have
def text(v, b):
    s = ''
    while v: s = DIGITS[v % b] + s; v //= b
    return s
def rows(bits):  # the largest number, the one below and the one above, in each base, before each stop, with and without zeros in front
    top = (1 << bits) - 1; out = []; before = (77, 0, top, top // 3, top - 1)
    for b in range(2, 37):
        for v in (top, top - 1, top + 1):
            for zeros in ('', '00'):
                for stop in STOPS:
                    n = len(out); s = zeros + text(v, b); s = (s.upper() if n % 3 == 0 else s).encode(); used = len(s)
                    if stop is not None: s += bytes([(ord(DIGITS[b]) if b < 36 else ord('~')) if stop == 'next' else stop]) + b'1'
                    out.append((before[(n + n // 5) % 5], b, len(s), s + b'1' * (152 - len(s)), v, used))
    return out
def exact(bits, before, v, used):
    n = bits // 8; fits = v < 1 << bits; return b'\xC3' * 16 + (v if fits else before).to_bytes(n, 'little') + b'\xC3' * (32 - n), used, 0 if fits else OUT_OF_RANGE, struct.unpack('<q', b'\xC3' * 8)[0]
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(b''.join(struct.pack('<QQ', len(R := rows(t)), 0) + b''.join(r[0].to_bytes(16, 'little') + struct.pack('<ii', *r[1:3]) + r[3] for r in R) for t in BITS)); sys.exit()
    data = open(sys.argv[1], 'rb').read(); g = pathlib.Path(__file__).with_name('gb10.txt'); gold = [l.split() for l in g.read_text().splitlines()[1:]] if g.exists() else None; other = wrong = at = 0; lines = []
    for c, t in enumerate(BITS):
        R = rows(t); part = data[at:][:len(R) * 64]; at += len(R) * 64; assert len(part) == len(R) * 64; lines.append(f'{hashlib.sha256(part).hexdigest()} {len(R)} u{t}'); miss = bool(gold) and gold[c] != lines[-1].split(); other += miss
        got = [(part[i:i + 48], *struct.unpack('<iiq', part[i + 48:i + 64])) for i in range(0, len(part), 64)]; w = [i for i, r in enumerate(R) if exact(t, r[0], r[4], r[5]) != got[i]]; wrong += len(w)
        if w or miss: print(f'u{t}', len(w), 'of', len(R), 'not exact;', 'NOT the GB10' if miss else '', *(['first', R[w[0]][3][:R[w[0]][2]][-20:], 'base', R[w[0]][1], 'got', got[w[0]][0][16:33].hex(), *got[w[0]][1:3]] if w else []))
    assert at == len(data)
    if '--digests' in sys.argv: g.write_text('# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the answers of each type, and their number\n' + '\n'.join(lines) + '\n')
    print(f'5 types, {at // 64} answers: {other if gold else "?"} types are not the GB10, {wrong} answers are not exact'); sys.exit(bool(other or wrong))
