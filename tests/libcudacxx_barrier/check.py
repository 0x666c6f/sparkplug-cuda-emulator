# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the seed. check.py FILE holds the answers of barrier.cu to gb10.txt, and every word to what C++ says:
each thread sees its neighbour's word of the same phase, the completion function has run once for each phase before any thread leaves it,
and after arrive_and_drop the phase waits for the threads that stay. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, struct, sys
T, B, SEED = 256, 2, 0x9E3779B9
M = 0xFFFFFFFF


def exact():
    out = []
    for b in range(B):
        for t in range(T):
            o = [((SEED * (p + 1) + ((t + 1 + p) % T) * 7 + b) & M) ^ ((2 * p + 1) << 24) for p in range(3)]
            o += [7, T - 1 - t, 9 if t < T // 2 else 0xC3C3C3C3]
            out += o
    for b in range(B):
        out += [9, 1]
    return out


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(struct.pack('<I', SEED)); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); n = 6 * T * B + 2 * B; assert len(data) == 4 * n, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-1] if g.exists() else None
    got = struct.unpack(f'<{n}I', data); want = exact(); bad = [i for i in range(n) if got[i] != want[i]]
    if bad: print(len(bad), 'words not as C++ says; the first:', bad[0], hex(got[bad[0]]), hex(want[bad[0]]))
    digest = hashlib.sha256(data).hexdigest()
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the {n} words\n{digest}\n')
    miss = bool(gold) and digest != gold
    print(f'{n} words: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
