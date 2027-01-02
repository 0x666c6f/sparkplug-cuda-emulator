"""check.py --inputs IN writes the name of the pairs, which midpoint.cu makes itself. check.py FILE: the answers of midpoint.cu against gb10.txt, and against the whole numbers of Python: half-way from a to b, a half goes to a."""
import hashlib, pathlib, struct, sys
M = 0xFFFFFFFF; N = 16384; TYPES = 'u8 i8 u16 i16 u32 i32 u64 i64 u128 i128 pointer'.split()
def mix(v): v ^= v >> 16; v = v * 0x85EBCA6B & M; v ^= v >> 13; v = v * 0xC2B2AE35 & M; return v ^ v >> 16
def operand(i, k, bits):
    top = 1 << bits - 1; ones = 2 * top - 1
    if i < 256: c = i & 15 if k else i >> 4; return (c - 3 if c < 7 else top + c - 10 if c < 14 else top >> 1 if c == 14 else top + (top >> 1)) & ones
    r = mix((i * 2 + k + 0x9E3779B9) & M); v = 0
    for j in range(4): v = v << 32 | mix((r + j * 0x1234567) & M)
    if r & 1: v = (v & ones) >> (r >> 8) % bits; v = -v if r & 2 else v
    return v & ones
def middle(a, b, bits, signed):
    if signed: a, b = (v - (1 << bits) if v >> bits - 1 else v for v in (a, b))
    return (a + (b - a) // 2 if b >= a else a - (a - b) // 2) & (1 << bits) - 1
HEAD = b'cuda-std-midpoint 10 types and pointers 16384 pairs both orders mix\n'
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(HEAD); sys.exit()
    data = open(sys.argv[1], 'rb').read(); assert len(data) == 22 * N * 16, len(data); g = pathlib.Path(__file__).with_name('gb10.txt')
    gold = [l.split()[0] for l in g.read_text().splitlines()[1:]] if g.exists() else None; other = wrong = 0
    for t, name in enumerate(TYPES):
        bits, signed = (16, 0) if name == 'pointer' else (int(name[1:]), name[0] == 'i'); X = [(operand(i, 0, bits), operand(i, 1, bits)) for i in range(N)]
        for o in range(2):
            part = data[(t * 2 + o) * N * 16:][:N * 16]; got = [l | h << 64 for l, h in struct.iter_unpack('<QQ', part)]; miss = bool(gold) and hashlib.sha256(part).hexdigest() != gold[t * 2 + o]; other += miss
            w = [i for i, v in enumerate(X) if middle(*v[::1 - 2 * o], bits, signed) != got[i]]; wrong += len(w)
            if w or miss: i = w[0] if w else 0; a, b = X[i][::1 - 2 * o]; print(name, 'b,a' if o else 'a,b', len(w), 'wrong,', sum(i < 256 for i in w), 'of the 256 extreme pairs; first', hex(a), hex(b), 'got', hex(got[i]), 'exact', hex(middle(a, b, bits, signed)))
    print(f'22 cases, {22 * N} answers: {other if gold else "?"} cases are not the GB10, {wrong} answers are not exact'); sys.exit(bool(other or wrong))
