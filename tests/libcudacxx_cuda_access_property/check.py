# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of access_property.cu to gb10.txt, and every word to two formulas:
in a kernel, libcu++ asks createpolicy, whose words a GB10 computes as docs/PTX_CREATEPOLICY.md says; on the host, libcu++ computes the range
itself (with a block start that it does not cut to 7 bits), and a fraction is 0 there, as libcu++ asks for SM 80 and the host is not one.
check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K = 2048, 34
M64 = (1 << 64) - 1
U, FIRST, LAST, DEMOTE = 0, 1, 2, 3  # cuda::__l2_evict_t
FRACTION = [(DEMOTE, U), (FIRST, U), (LAST, U), (DEMOTE, FIRST), (LAST, FIRST)]  # normal, streaming, persisting, normal+streaming, persisting+streaming
RANGE = [(DEMOTE, U), (FIRST, U), (LAST, U), (U, FIRST), (DEMOTE, FIRST), (FIRST, FIRST), (LAST, FIRST)]
GLOBAL = 0x10F0000000000000
RUN_STEPS = [0x80001, 0x100002, 0x200003, 0x400006, 0x80000B, 0x1000016, 0x200002B, 0x4000055, 0x80000A9, 0x10000151, 0x200002A1, 0x40000541, 0x80000A81]
F = [1.0, 0.5, 0.25, 0.0625, 0.9999999, 1e-7, 0.75, 0.33, 0.1, 0.0625001, 0.9375, 0.937499]


def f32(x): return struct.unpack('<f', struct.pack('<f', x))[0]


def fraction_device(pri, sec, f):  # createpolicy.fractional: the integer part of f * 15.99f, its low 4 bits
    p = f32(f * f32(15.99)); n = 0xFFFFFFFF if p >= 4294967296.0 else int(p) if p >= 1.0 else 0
    return (n & 15) << 52 | sec << 56 | pri << 57 | 2 << 59


def range_device(pri, sec, ptr, primary, total):  # createpolicy.range, for a total known only at run time
    c = sum(total >= s for s in RUN_STEPS); sh = 12 + c; start = ptr >> sh; end = (ptr + ((primary + (1 << sh) - 1) & 0xFFFFFFFF)) >> sh
    return c << 52 | sec << 56 | pri << 57 | 3 << 59 | (start & 0x7F) << 44 | min(end - start, 127) << 37


def range_host(pri, sec, ptr, primary, total):  # cuda::__block_encoding_host of libcu++ 3.5.0
    e = max((total - 1).bit_length() - 19, 0); sh = 12 + e
    start = (ptr >> sh) & 0xFFFFFFFF; end = ((ptr + primary + (1 << sh) - 1) >> sh) & 0xFFFFFFFF
    return (min(max((end - start) & 0xFFFFFFFF, 1), 127) << 37 | start << 44 | e << 52 | sec << 56 | pri << 57 | 3 << 59) & M64


def exact(addr, sizes, fbits):
    primary, total = sizes & 0xFFFFFFFF, sizes >> 32; f = struct.unpack('<f', struct.pack('<I', fbits))[0]
    kernel = [fraction_device(p, s, f) for p, s in FRACTION] + [range_device(p, s, addr, primary, total) for p, s in RANGE]
    kernel += [GLOBAL] + [fraction_device(p, U, 1.0) for p in (DEMOTE, FIRST, LAST)] + [GLOBAL]
    host = [0] * 5 + [range_host(p, s, addr, primary, total) for p, s in RANGE] + [GLOBAL, 0, 0, 0, GLOBAL]
    return kernel + host


def rows():
    r = random.Random('access_property'); out = []
    for i in range(N):
        total = r.choice([1, 4096, 4097, 1 << 19, (1 << 19) + 1, 1 << 20, 1 << 24, 1 << 31, (1 << 31) + 1, 0xFFFFFFFF, 3 << 30]) if i % 2 else r.randint(1, 0xFFFFFFFF) >> r.randrange(32)
        total = max(total, 1); primary = r.randint(1, total) if i % 3 else r.choice([1, total, max(1, total // 2)])
        addr = r.choice([0, 1 << 40, 0x7F0000000000, 0xFFFFF000, (1 << 47) - 4096]) + r.getrandbits(r.choice([0, 12, 20, 32])) if i % 4 else r.getrandbits(48)
        f = r.choice(F) if i % 2 == 0 else r.uniform(1e-6, 1.0)
        out.append((addr, primary | total << 32, struct.unpack('<I', struct.pack('<f', f))[0]))
    return out


def packed(rs): return b''.join(struct.pack('<3Q', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data)); bad = [i for i, x in enumerate(X) if list(got[i]) != exact(*x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad:
        e = exact(*X[bad[0]]); print(len(bad), 'rows not as the formulas say; the first', X[bad[0]], 'words', [j for j in range(K) if got[bad[0]][j] != e[j]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 34 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as the formulas say'); sys.exit(bool(miss or bad))
