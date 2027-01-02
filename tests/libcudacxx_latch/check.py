# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the seed. check.py FILE holds the answers of latch.cu to gb10.txt, and every word to what C++ says:
try_wait is false before anyone counts down, wait returns only when all words are written, try_wait is true once the latch is open,
and count_down(2) of every thread opens a latch of twice the threads. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, struct, sys
T, B, SEED = 256, 2, 0x2545F491
M = 0xFFFFFFFF


def exact():
    return [w for b in range(B) for t in range(T) for w in (0, (SEED ^ ((((t * 37 + 11) % T) * 0x01000193) & M) ^ b) & M, 1, 1)]


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(struct.pack('<I', SEED)); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); n = 4 * T * B; assert len(data) == 4 * n, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-1] if g.exists() else None
    got = struct.unpack(f'<{n}I', data); want = exact(); bad = [i for i in range(n) if got[i] != want[i]]
    if bad: print(len(bad), 'words not as C++ says; the first:', bad[0], hex(got[bad[0]]), hex(want[bad[0]]))
    digest = hashlib.sha256(data).hexdigest()
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the {n} words\n{digest}\n')
    miss = bool(gold) and digest != gold
    print(f'{n} words: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
