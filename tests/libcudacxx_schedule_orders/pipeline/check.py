# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the seed. check.py FILE holds the answers of pipeline.cu to gb10.txt, and every word to what C++ says:
each consumer reads every chunk in its stage once, in the order of the chunks, and the copies of a thread's own pipeline are in
when it waits for them. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, struct, sys
T, HALF, B, CHUNKS, OWN, SEED = 256, 128, 2, 8, 4, 0x919E11E5
M = 0xFFFFFFFF


def mix(seed, i):
    x = ((seed ^ i) * 0x9E3779B1) & M
    x ^= x >> 16
    return (x * 0x7FEB352D) & M


def exact():
    words = []
    for b in range(B):
        for t in range(HALF):
            acc = 0
            for c in range(CHUNKS):
                w = [mix(SEED, (b * CHUNKS + c) * HALF * 4 + 4 * t + k) for k in range(4)]
                acc = (acc * 3 + (w[0] ^ w[1]) + ((w[2] << 1) & M) - w[3]) & M
            words.append(acc)
        for t in range(T):
            m = [[mix(~SEED & M, ((b * T + t) * OWN + i) * 2 + k) for k in range(2)] for i in range(OWN)]
            s = (m[0][0] * 5 + m[0][1]) & M
            for i in range(1, OWN):
                s = (s * 5 + (m[i][0] ^ (m[i][1] >> i))) & M
            words.append(s)
    return words


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(struct.pack('<I', SEED)); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); n = (HALF + T) * B; assert len(data) == 4 * n, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-1] if g.exists() else None
    got = struct.unpack(f'<{n}I', data); want = exact(); bad = [i for i in range(n) if got[i] != want[i]]
    if bad: print(len(bad), 'words not as C++ says:', [(i, hex(got[i]), hex(want[i])) for i in bad[:6]])
    digest = hashlib.sha256(data).hexdigest()
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the {n} words\n{digest}\n')
    miss = bool(gold) and digest != gold
    print(f'{n} words: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
