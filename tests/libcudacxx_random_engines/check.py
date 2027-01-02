"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of engines.cu to gb10.txt and to the engines below, written from their definition in C++26 and not from CUDA's header.
check.py --standard: the ten thousandth word from the default seed, which C++ gives for each engine. check.py --controls: in how many rows the wrong seed must show."""
import hashlib, pathlib, random, struct, sys
N = 512; NAMES = ('minstd_rand0', 'minstd_rand', 'philox4x32', 'philox4x64'); KEEP = 0xC3C3C3C3C3C3C3C3; M64 = (1 << 64) - 1
STANDARD = {'minstd_rand0': 1043618065, 'minstd_rand': 399268537, 'philox4x32': 1955073260, 'philox4x64': 3409172418970261260}
class Minstd:
    P = 2147483647
    def __init__(s, a, seed): s.a = a; s.x = seed % s.P or 1
    def __call__(s): s.x = s.x * s.a % s.P; return s.x
    def discard(s, z): s.x = s.x * pow(s.a, z, s.P) % s.P
class Philox:  # a counter of four words and a place in it: word number n is word n % 4 of block n // 4
    def __init__(s, w, seed, M, C): s.w = w; s.m = (1 << w) - 1; s.key = seed & s.m; s.M = M; s.C = C; s.start = s.n = 0
    def block(s, c):
        x = [c >> s.w * k & s.m for k in range(4)]; k0, k1 = s.key, 0
        for _ in range(10):
            p, q = x[0] * s.M[0], x[2] * s.M[1]; x = [q >> s.w ^ x[1] ^ k0, q & s.m, p >> s.w ^ x[3] ^ k1, p & s.m]; k0 = k0 + s.C[0] & s.m; k1 = k1 + s.C[1] & s.m
        return x
    def __call__(s): v = s.block(s.start + s.n // 4 & (1 << 4 * s.w) - 1)[s.n % 4]; s.n += 1; return v
    def discard(s, z): s.n += z
    def set_counter(s, c): s.start = sum((v & s.m) << s.w * (3 - k) for k, v in enumerate(c)); s.n = 0
def engine(name, seed):
    if name == 'minstd_rand0': return Minstd(16807, seed)
    if name == 'minstd_rand': return Minstd(48271, seed)
    if name == 'philox4x32': return Philox(32, seed, (0xD2511F53, 0xCD9E8D57), (0x9E3779B9, 0xBB67AE85))
    return Philox(64, seed, (0xD2E7470EE14C6C93, 0xCA5A826395121157), (0x9E3779B97F4A7C15, 0xBB67AE8584CAA73B))
def default(name): return 1 if name[0] == 'm' else 20111115
def rows():
    r = random.Random('cuda::std engines'); edge = (0, 1, 2, 20111115, 2147483646, 2147483647, 2147483648, (1 << 32) - 1, 1 << 32, (1 << 32) + 1, 1 << 63, M64); jumps = (0, 1, 2, 3, 4, 5, 7, 8, 9999, (1 << 32) - 1, 1 << 34, (1 << 34) - 3, 1 << 40, (1 << 63) - 1, M64 - 4, M64); out = []
    for i in range(N):
        big = [r.getrandbits(64) for _ in range(4)]; top = [M64] * 4
        out.append((edge[i % 12] if i < 192 else r.getrandbits(r.randint(1, 64)), jumps[i % 16] if i < 384 else r.getrandbits(r.randint(1, 64)), big if i % 4 else top if i % 8 else [0, 0, 0, M64] if i % 16 else [0, M64, M64, M64]))
    return out
def exact(name, i, row, add=0):
    seed, jump, counter = row; width = 64; new = lambda: engine(name, seed + add & (1 << width) - 1); w = [KEEP] * 28; e = new(); w[:16] = [e() for _ in range(16)]
    e = new(); e.discard(jump); w[16:18] = e(), e(); e = new(); e(); e(); e(); e.discard(jump); w[18:20] = e(), e(); w[20] = 15
    if name[0] == 'p': e = new(); e(); e.set_counter(counter); w[21:27] = [e() for _ in range(6)]
    if i == 0: e = engine(name, default(name)); e.discard(9999); w[27] = e()
    return w
if __name__ == '__main__':
    X = rows()
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(b''.join(struct.pack('<6Q', s, j, *c) for s, j, c in X)); sys.exit()
    if sys.argv[1] == '--standard':
        for n in NAMES: e = engine(n, default(n)); [e() for _ in range(9999)]; v = e(); print(n, v, 'as in the standard' if v == STANDARD[n] else f'NOT {STANDARD[n]}')
        sys.exit()
    if sys.argv[1] == '--controls': print('FAULT_SEED', {n: sum(exact(n, i, x) != exact(n, i, x, 1) for i, x in enumerate(X)) for n in NAMES}, 'of', N, 'each'); sys.exit()
    data = open(sys.argv[1], 'rb').read(); size = N * 224; assert len(data) == 4 * size, len(data); g = pathlib.Path(__file__).with_name('gb10.txt'); gold = [l.split() for l in g.read_text().splitlines()[1:]] if g.exists() else None; other = wrong = 0; lines = []
    for c, n in enumerate(NAMES):
        part = data[c * size:][:size]; got = [list(struct.unpack('<28Q', part[i * 224:][:224])) for i in range(N)]; lines.append(f'{hashlib.sha256(part).hexdigest()} {got[0][27]} {n}'); miss = bool(gold) and gold[c] != lines[-1].split(); other += miss; assert got[0][27] == STANDARD[n] or miss or not gold
        bad = [i for i, x in enumerate(X) if exact(n, i, x) != got[i]]; wrong += len(bad)
        if bad or miss: e = exact(n, bad[0], X[bad[0]]) if bad else []; k = next((k for k in range(28) if bad and e[k] != got[bad[0]][k]), None); print(n, len(bad), 'of', N, 'rows not exact;', 'NOT the GB10' if miss else '', *(['first: row', bad[0], 'word', k, 'got', hex(got[bad[0]][k]), 'want', hex(e[k])] if bad else []))
    if '--digests' in sys.argv: g.write_text('# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 512 rows of 28 words, and the ten thousandth word from the default seed, of each engine\n' + '\n'.join(lines) + '\n')
    print(f'4 engines, {4 * N} rows: {other if gold else "?"} engines are not the GB10, {wrong} rows are not exact'); sys.exit(bool(other or wrong))
