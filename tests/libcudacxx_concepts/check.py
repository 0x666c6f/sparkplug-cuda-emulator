# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of concepts.cu to gb10.txt, and every word to what C++17 says:
which of the 27 concepts each of the 12 types meets, the path that they choose, and the two values after ranges::swap.
check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K = 2048, 4
M64 = (1 << 64) - 1
TYPES = 'i8 u16 int ull float double bool Base Derived MoveOnly NoDefault ptr'.split()
CONCEPTS = ('same_as<int> integral signed_integral unsigned_integral floating_point derived_from<Base> convertible_to<long_long> common_with<int> '
            'common_reference_with<T&,const_T&> assignable_from<T&,const_T&> constructible_from<int> default_initializable move_constructible '
            'copy_constructible destructible swappable movable copyable semiregular regular equality_comparable totally_ordered '
            'invocable<Neg> predicate<IsOdd> relation<Less> equivalence_relation<Less> strict_weak_order<Less>').split()
ARITH = set(TYPES[:7]); ALL = set(TYPES)
MEETS = {  # the types that meet each concept
    'same_as<int>': {'int'}, 'integral': {'i8', 'u16', 'int', 'ull', 'bool'}, 'signed_integral': {'i8', 'int'},
    'unsigned_integral': {'u16', 'ull', 'bool'},  # bool is integral and not signed
    'floating_point': {'float', 'double'}, 'derived_from<Base>': {'Base', 'Derived'}, 'convertible_to<long_long>': ARITH, 'common_with<int>': ARITH | {'NoDefault'},  # int converts to NoDefault
   
    'common_reference_with<T&,const_T&>': ALL, 'assignable_from<T&,const_T&>': ALL - {'MoveOnly'},
    'constructible_from<int>': ARITH | {'MoveOnly', 'NoDefault'},  # an aggregate is not made from parentheses before C++20
    'default_initializable': ALL - {'NoDefault'}, 'move_constructible': ALL, 'copy_constructible': ALL - {'MoveOnly'}, 'destructible': ALL,
    'swappable': ALL, 'movable': ALL, 'copyable': ALL - {'MoveOnly'}, 'semiregular': ALL - {'MoveOnly', 'NoDefault'},
    'regular': ARITH | {'Base', 'Derived', 'ptr'}, 'equality_comparable': ARITH | {'Base', 'Derived', 'ptr'},  # Derived finds the friends of Base
    'totally_ordered': ARITH | {'ptr'}, 'invocable<Neg>': ARITH, 'predicate<IsOdd>': ARITH, 'relation<Less>': ARITH,
    'equivalence_relation<Less>': ARITH, 'strict_weak_order<Less>': ARITH}
MASK = {t: sum(1 << i for i, c in enumerate(CONCEPTS) if t in MEETS[c]) for t in TYPES}


def sx(v, b): v &= (1 << b) - 1; return v - (1 << b) if v >> (b - 1) else v


def enc(t, v):
    return {'i8': v & 0xFF, 'u16': v & 0xFFFF, 'int': v & 0xFFFFFFFF, 'ull': v, 'float': v & 0xFFFFFFFF, 'double': v, 'bool': int(v != 0),
            'Base': v, 'Derived': v, 'MoveOnly': v, 'NoDefault': v & 0xFFFFFFFF, 'ptr': v % 4}[t]


def path(t, v):
    if t in ('i8', 'int'): b = 8 if t == 'i8' else 32; return sx(-sx(v, b), b) & M64
    if t in ('u16', 'ull', 'bool'): return 1 if t == 'bool' else ~v & (0xFFFF if t == 'u16' else M64)
    if t in ('float', 'double'): return (enc(t, v) * 3 + 2) & M64
    if t in ('Base', 'Derived'): return (v * 3 + 1) & M64
    if t == 'MoveOnly': return v ^ 0x4D4F
    if t == 'NoDefault': return (v & 0xFFFFFFFF) + 7
    return 0


SPECIAL = [0, 1, M64, 0x80, 0x7F, 0xFFFF, 0x8000, 0x80000000, 0x7FC00001, 0x7F800000, 0xFFF0000000000001, 1 << 63, 0x3FF0000000000000, 5]


def rows():
    r = random.Random('concepts'); return [(i, r.choice(SPECIAL) if i % 3 else r.getrandbits(64), r.choice(SPECIAL) if i % 5 == 0 else r.getrandbits(64)) for i in range(N)]


def exact(i, v, w): t = TYPES[i % 12]; return [MASK[t], path(t, v), enc(t, w), enc(t, v)]


def packed(rs): return b''.join(struct.pack('<3Q', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data)); bad = [i for i, x in enumerate(X) if list(got[i]) != exact(*x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    for t in sorted({TYPES[X[b][0] % 12] for b in bad}, key=TYPES.index):
        b = next(b for b in bad if TYPES[X[b][0] % 12] == t); e = exact(*X[b]); d = got[b][0] ^ e[0]
        print(t, 'words', [j for j in range(K) if got[b][j] != e[j]], 'concepts that differ', [CONCEPTS[i] for i in range(27) if d >> i & 1])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 4 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as C++ says'); sys.exit(bool(miss or bad))
