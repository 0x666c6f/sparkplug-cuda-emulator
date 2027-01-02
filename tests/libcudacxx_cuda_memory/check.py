# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of memory.cu to gb10.txt, and every word to what libcu++
documents: offsets of align_up and align_down in a region aligned to 512 bytes, half-open ranges, a global, shared or local pointer from its own
address space alone, and discard_memory that leaves every byte outside the whole 128-byte lines of its range. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K, T, REGION = 2048, 8, 256, 4096


def rows():
    r = random.Random('memory'); out = []
    for i in range(N):
        out.append(tuple(r.getrandbits(32) if r.random() < .7 else r.choice([0, 1, 127, 128, 255, 256, 4095, 4096, 0xFFFFFFFF]) for _ in range(8)))
    return out


def exact(x):
    off = x[0] % REGION; a = 1 << (x[1] % 9)
    up, down = -(-off // a) * a, off // a * a; al = int(off % a == 0)
    lo = x[2] % REGION; hi = lo + x[3] % (REGION - lo + 1)
    a1 = x[4] % REGION; a2 = a1 + x[5] % 64; b1 = x[6] % REGION; b2 = b1 + x[7] % 64
    overlap = int(a1 < b2 and b1 < a2)
    spaces = 1 << 0 | 1 << 5 | 1 << 11 | 1 << 16  # global, shared and local pointers each in their own space alone
    return [up, down, al | al << 1, 3, int(lo <= off < hi), overlap, spaces, 0]


def packed(rs): return b''.join(struct.pack('<8I', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data))
    want = [exact(x) for x in X]
    for i in range(N):
        want[i][7] = ((i % T + 3) % T) << 32  # no byte changed outside the lines, and the byte of the thread three on
    bad = [i for i in range(N) if list(got[i]) != want[i]]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad:
        print(len(bad), 'rows not as libcu++ says; the first', bad[0], X[bad[0]], 'words', [j for j in range(K) if got[bad[0]][j] != want[bad[0]][j]], [hex(v) for v in got[bad[0]]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 8 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as libcu++ says'); sys.exit(bool(miss or bad))
