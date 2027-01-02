# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the seed. check.py FILE holds the answers of semaphore.cu to gb10.txt, and every word to what C++ says:
a counting_semaphore of 4 lets at most 4 threads in at once and all of them in the end, a binary_semaphore is a lock, and the counts left
after release and try_acquire are those the calls leave. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, struct, sys
T, B, SEED = 256, 2, 0xA5A5F00D
M = 0xFFFFFFFF


def exact():
    head, seq = [], []
    for b in range(B):
        total = 0
        for t in range(T): total = (total + (SEED ^ t)) & M
        head += [1, T, total, 0]
        count, q = 4, [4]
        q += [1, 0, 1]                     # the binary semaphore: free, taken, free again
        q.append(int(count > 0)); count -= 1   # try_acquire
        count += 1; count -= 1; q.append(1)    # release(1), acquire
        for i in range(6, 16):
            got = count > 0; q.append(int(got))
            if got:
                count -= 1
                if SEED >> i & 1: count += 1
        seq += q
    return head + seq


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(struct.pack('<I', SEED)); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); n = 4 * B + 16 * B; assert len(data) == 4 * n, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-1] if g.exists() else None
    got = struct.unpack(f'<{n}I', data); want = exact(); bad = [i for i in range(n) if got[i] != want[i]]
    if bad: print(len(bad), 'words not as C++ says:', [(i, hex(got[i]), hex(want[i])) for i in bad[:6]])
    digest = hashlib.sha256(data).hexdigest()
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the {n} words\n{digest}\n')
    miss = bool(gold) and digest != gold
    print(f'{n} words: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
