"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of plus.cu to gb10.txt and to what C++ asks."""
import hashlib, pathlib, struct, sys
BITS = (8, 16, 32, 64, 128); INVALID = 22; DIGITS = '0123456789abcdefghijklmnopqrstuvwxyz'
def text(v, b):
    s = ''
    while v: s = DIGITS[v % b] + s; v //= b
    return s
def rows(bits):  # each text in each base over each number before; the bytes behind the end are digits
    top = (1 << bits) - 1; out = []
    for b in range(2, 37):
        for s in ('+', '+0', '+1', '+' + text(top, b), '+' + text(top + 1, b), '++1', '+-1', '-+1', '+ 1', '+' + (DIGITS[b] if b < 36 else '~') + '1', '-', '-1'):
            for before in (77, 0, top, top // 3): out.append((before, b, len(s), s.encode() + b'1' * (152 - len(s))))
    return out
def exact(bits, before): n = bits // 8; return b'\xC3' * 16 + before.to_bytes(n, 'little') + b'\xC3' * (32 - n), 0, INVALID, struct.unpack('<q', b'\xC3' * 8)[0]
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(b''.join(struct.pack('<QQ', len(R := rows(t)), 0) + b''.join(r[0].to_bytes(16, 'little') + struct.pack('<ii', *r[1:3]) + r[3] for r in R) for t in BITS)); sys.exit()
    data = open(sys.argv[1], 'rb').read(); g = pathlib.Path(__file__).with_name('gb10.txt'); gold = [l.split() for l in g.read_text().splitlines()[1:]] if g.exists() else None; other = wrong = at = 0; lines = []
    for c, t in enumerate(BITS):
        R = rows(t); part = data[at:][:len(R) * 64]; at += len(R) * 64; assert len(part) == len(R) * 64; lines.append(f'{hashlib.sha256(part).hexdigest()} {len(R)} u{t}'); miss = bool(gold) and gold[c] != lines[-1].split(); other += miss
        got = [(part[i:i + 48], *struct.unpack('<iiq', part[i + 48:i + 64])) for i in range(0, len(part), 64)]; w = [i for i, r in enumerate(R) if exact(t, r[0]) != got[i]]; wrong += len(w)
        if w or miss: print(f'u{t}', len(w), 'of', len(R), 'not exact;', 'NOT the GB10' if miss else '', *(['first', R[w[0]][3][:R[w[0]][2]][-20:], 'base', R[w[0]][1], 'got', got[w[0]][0][16:33].hex(), *got[w[0]][1:3]] if w else []))
    assert at == len(data)
    if '--digests' in sys.argv: g.write_text('# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the answers of each type, and their number\n' + '\n'.join(lines) + '\n')
    print(f'5 types, {at // 64} answers: {other if gold else "?"} types are not the GB10, {wrong} answers are not exact'); sys.exit(bool(other or wrong))
