# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the seed. check.py FILE holds the answers of barrier.cu to gb10.txt, and every word to what C++ says:
a phase of a cuda::barrier ends when all arrivals are in, its completion runs once before anyone goes on, arrive(2) counts twice,
and arrive_and_drop takes a thread out of the phases after. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, struct, sys
T, B, SEED = 256, 3, 0xBA55EED5
M = 0xFFFFFFFF


def mix(seed, i):
    x = (((seed ^ i) & M) * 0x9E3779B1) & M
    x ^= x >> 15
    return (x * 0x85EBCA77) & M


def exact():
    words = []
    for b in range(B):
        acc, mixed, phases = [0] * T, SEED, 0
        for p in range(3):
            word = [mix(SEED + p, b * T + t) for t in range(T)]
            mixed ^= 0xC0FFEE + phases; phases += 1
            acc = [((acc[t] * 31 + word[(t + 1 + 17 * p) % T]) & M) ^ mixed for t in range(T)]
        for p in (3, 4):
            word = [mix(SEED + p, t) for t in range(T // 2)]
            mixed ^= 0xC0FFEE + phases; phases += 1
            acc[:T // 2] = [(acc[t] * 7 + word[(t + 5 * p) % (T // 2)] + mixed) & M for t in range(T // 2)]
            mixed ^= 0xC0FFEE + phases; phases += 1
        words += acc + [phases, mixed, 1, 0x600D]
    return words


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(struct.pack('<I', SEED)); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); n = (T + 4) * B; assert len(data) == 4 * n, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-1] if g.exists() else None
    got = struct.unpack(f'<{n}I', data); want = exact(); bad = [i for i in range(n) if got[i] != want[i]]
    if bad: print(len(bad), 'words not as C++ says:', [(i, hex(got[i]), hex(want[i])) for i in bad[:6]])
    digest = hashlib.sha256(data).hexdigest()
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the {n} words\n{digest}\n')
    miss = bool(gold) and digest != gold
    print(f'{n} words: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
