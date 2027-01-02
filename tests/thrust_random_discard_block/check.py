"""check.py --inputs IN writes the name of the case, which discard_block.cu fixes. check.py OUT holds the 49 words of discard_block.cu to
nvcc135.txt, the words of the same source built by nvcc 13.5 (CCCL 3.5.0) for the host, and to the words computed here from C++'s definitions,
not from Thrust's header: discard_block_engine of [rand.adapt.disc] over subtract_with_carry_engine<uint32, 24, 10, 24> of [rand.eng.sub],
seeded from linear_congruential_engine<40014, 0, 2147483563> with 19780503. Host values only: no native answer holds them.
check.py OUT --reference writes nvcc135.txt from the words of that nvcc build. check.py --controls: what the control must change."""
import hashlib, pathlib, struct, sys
HEAD = b'thrust::ranlux24 default seed, 48 words over two blocks, then base()()\n'


class Swc:  # w = 24 takes one LCG word per element
    def __init__(s, w=24, short=10, long=24, seed=19780503):
        s.s, s.r, s.m = short, long, 1 << w; z = seed; s.x = []
        for _ in range(long): z = z * 40014 % 2147483563; s.x.append(z % s.m)
        s.c = int(s.x[-1] == 0); s.k = 0
    def __call__(s):
        y = s.x[(s.k - s.s) % s.r] - s.x[s.k] - s.c; s.c = int(y < 0); y %= s.m; s.x[s.k] = y; s.k = (s.k + 1) % s.r; return y


class Block:  # p words of each block, the first r of them used
    def __init__(s, p, r): s.e, s.p, s.r, s.n = Swc(), p, r, 0
    def __call__(s):
        if s.n >= s.r:
            for _ in range(s.p - s.n): s.e()
            s.n = 0
        s.n += 1; return s.e()


def expected(used=23):
    e = Block(223, used); return [e() for _ in range(48)] + [e.e()]


NEXT = 7778508  # base word 449: 48 used words of 2 full blocks of 223, then word 3 of the third block
t = Block(223, 23); [t() for _ in range(9999)]
assert t() == 9901578, 'the 10000th word of ranlux24 that C++ gives'
assert expected()[48] == NEXT and expected(22)[48] == 11637358
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(HEAD); sys.exit()
    want = expected()
    if sys.argv[1] == '--controls':
        c = expected(22); print('FAULT_USED_BLOCK', sum(a != b for a, b in zip(want[:48], c[:48])), 'of 48 words change; next base word', c[48]); sys.exit()
    ref = pathlib.Path(__file__).with_name('nvcc135.txt'); data = open(sys.argv[1], 'rb').read()
    if len(data) != 8 * len(want): print(f'{len(data)} bytes, not the {8 * len(want)} of this case - not nvcc 13.5'); sys.exit(1)
    got = list(struct.unpack(f'<{len(want)}Q', data)); digest = hashlib.sha256(data).hexdigest()
    if '--reference' in sys.argv: ref.write_text('# nvcc 13.5 (V13.5.79, CCCL 3.5.0), host build of discard_block.cu: SHA-256 of the 49 words\n' + digest + '\n')
    wrong = [i for i, (w, g) in enumerate(zip(want, got)) if w != g]
    same = digest == ref.read_text().splitlines()[1].split()[0]
    print(f'{len(want)} words: {len(wrong)} not as C++ defines them{" at " + " ".join(map(str, wrong[:12])) + (" ..." if len(wrong) > 12 else "") if wrong else ""}, next base word {got[48]} -', 'nvcc 13.5' if same else 'NOT nvcc 13.5')
    sys.exit(bool(wrong) or not same or got[48] != NEXT)
