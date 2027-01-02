# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the seed. check.py FILE holds the answers of atomic.cu to gb10.txt, and every word to what C++ says:
each read-modify-write of every thread counts once, whatever order the threads ran in. check.py FILE --digests writes gb10.txt
from the answers of a GB10."""
import hashlib, pathlib, struct, sys
T, B, SEED = 256, 4, 0x5EED0A7C
M = 0xFFFFFFFF


def mix(seed, i):
    x = ((seed ^ i) * 0x9E3779B1) & M
    x ^= x >> 15
    x = (x * 0x85EBCA77) & M
    return x ^ (x >> 13)


def signed(x):
    return x - (1 << 32) if x >> 31 else x


def exact():
    words, dsum, dand, dor, dxor, dcas, wide, low, high = [], 0, M, 0, 0, 0, 0, 0x7FFFFFFF, -0x80000000
    for b in range(B):
        add, ands, ors, xors, cas = 0, M, 0, 0, 0
        for t in range(T):
            v = mix(SEED, b * T + t)
            add = (add + v) & M; ands &= v | 0x01010101; ors |= v & 0x10204080; xors ^= v; cas = (cas + (v >> 8)) & M
            dsum = (dsum + (v ^ b)) & M; dand &= v | 0x02040810; dor |= v & 0x01100110; dxor ^= (v + b) & M
            wide = (wide + (v << (t & 7))) & (1 << 64) - 1; low = min(low, signed(v)); high = max(high, signed(v))
            dcas = (dcas + mix(v, 1)) & M
        words += [add, ands, ors, xors, T, T - 1, cas, 1, 1, T, 7, 9]
    words += [dsum, dand, dor, dxor, dcas, T * B, wide & M, wide >> 32, low & M, high & M, 1, (low & M) ^ 5 ^ 3]
    return words


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(struct.pack('<I', SEED)); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); n = 12 * B + 12; assert len(data) == 4 * n, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-1] if g.exists() else None
    got = struct.unpack(f'<{n}I', data); want = exact(); bad = [i for i in range(n) if got[i] != want[i]]
    if bad: print(len(bad), 'words not as C++ says:', [(i, hex(got[i]), hex(want[i])) for i in bad[:6]])
    digest = hashlib.sha256(data).hexdigest()
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the {n} words\n{digest}\n')
    miss = bool(gold) and digest != gold
    print(f'{n} words: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
