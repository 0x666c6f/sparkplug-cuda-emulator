# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes a word that ticket.cu does not read. check.py FILE exits with 2 unless the blocks hold each ticket
0 to 7 once and the warps of each block each ticket 0 to 3 once, with 1 when those are not the tickets of the GB10 in gb10.txt, and
with 0 when they are. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, struct, sys
B, W = 8, 4

if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(struct.pack('<I', 0)); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); n = B + B * W; assert len(data) == 4 * n, len(data)
    got = struct.unpack(f'<{n}I', data)
    tickets = sorted(got[:B]) == list(range(B)) and all(sorted(got[B + W * b:B + W * b + W]) == list(range(W)) for b in range(B))
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-1] if g.exists() else None
    digest = hashlib.sha256(data).hexdigest()
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the {n} tickets\n{digest}\n')
    print(f'blocks {list(got[:B])}, warps of block 0 {list(got[B:B + W])}:',
          'no tickets' if not tickets else 'the tickets of the GB10' if digest == gold else 'not the tickets of the GB10')
    sys.exit(2 if not tickets else 0 if digest == gold else 1)
