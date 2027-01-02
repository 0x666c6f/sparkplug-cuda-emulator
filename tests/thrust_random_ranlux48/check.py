"""check.py --inputs IN writes the name of the case, which ranlux48.cu fixes. check.py OUT holds the 26 words of ranlux48.cu to nvcc135.txt,
the words of the same source built by nvcc 13.5 (CCCL 3.5.0) for the host, and to the words computed here from C++'s definitions of
subtract_with_carry_engine<uint64, 48, 5, 12> and discard_block_engine<., 389, 11>, with Thrust's seeding: one word of
linear_congruential_engine<40014, 0, 2147483563> for each 48-bit element. Host values only: no native answer holds them.
The standard library seeds each element from two words. Those words are computed here too, only to refuse them: a build that gives them is
not Thrust's. check.py OUT --reference writes nvcc135.txt from the words of that nvcc build. check.py --controls: what the control changes."""
import hashlib, pathlib, struct, sys
HEAD = b'thrust::ranlux48 default seed: 24 words, base word 10000, ranlux48 word 10000\n'


def base(words_per=1):
    z = 19780503; x = []
    for _ in range(12):
        v = 0
        for j in range(words_per): z = z * 40014 % 2147483563; v += z << 32 * j
        x.append(v % (1 << 48))
    st = [x, int(x[-1] == 0), 0]
    def nxt():
        x, c, k = st; y = x[(k - 5) % 12] - x[k] - c; st[1] = int(y < 0); y %= 1 << 48; x[k] = y; st[2] = (k + 1) % 12; return y
    return nxt


def block(used=11, words_per=1):
    b = base(words_per); n = [0]
    def nxt():
        if n[0] >= used:
            for _ in range(389 - n[0]): b()
            n[0] = 0
        n[0] += 1; return b()
    return nxt


def expected(used=11, words_per=1):
    e = block(used, words_per); w = [e() for _ in range(24)]
    b = base(words_per); [b() for _ in range(9999)]; w.append(b())
    r = block(used, words_per); [r() for _ in range(9999)]; w.append(r())
    return w


THRUST_10000 = (192113843633948, 88229545517833)  # ranlux48_base and ranlux48, as thrust's headers state them
STANDARD = expected(words_per=2)                  # the standard library's words: refused
assert tuple(expected()[24:]) == THRUST_10000 and tuple(STANDARD[24:]) == (61839128582725, 249142670248501)
assert all(a != b for a, b in zip(expected(), STANDARD))
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(HEAD); sys.exit()
    want = expected()
    if sys.argv[1] == '--controls':
        c = expected(10); print('FAULT_USED_BLOCK', sum(a != b for a, b in zip(want, c)), 'of 26 words change; ranlux48 word 10000', c[25]); sys.exit()
    ref = pathlib.Path(__file__).with_name('nvcc135.txt'); data = open(sys.argv[1], 'rb').read()
    if len(data) != 8 * len(want): print(f'{len(data)} bytes, not the {8 * len(want)} of this case - not nvcc 13.5'); sys.exit(1)
    got = list(struct.unpack(f'<{len(want)}Q', data)); digest = hashlib.sha256(data).hexdigest()
    if got == STANDARD: print('refused: these are the standard library\'s words (two seed words an element), not Thrust\'s'); sys.exit(1)
    if '--reference' in sys.argv: ref.write_text('# nvcc 13.5 (V13.5.79, CCCL 3.5.0), host build of ranlux48.cu: SHA-256 of the 26 words\n' + digest + '\n')
    wrong = [i for i, (w, g) in enumerate(zip(want, got)) if w != g]
    same = digest == ref.read_text().splitlines()[1].split()[0]
    print(f'{len(want)} words: {len(wrong)} not as Thrust seeds and C++ defines them{" at " + " ".join(map(str, wrong[:12])) + (" ..." if len(wrong) > 12 else "") if wrong else ""}, word 10000 {got[24]} {got[25]} -', 'nvcc 13.5' if same else 'NOT nvcc 13.5')
    sys.exit(bool(wrong) or not same)
