# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the one word that numbers.cu does not read. check.py FILE holds its 52 words to gb10.txt, and to each constant
worked out to 60 digits with Python's decimal and rounded once to float and to double. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import decimal, hashlib, pathlib, struct, sys
from decimal import Decimal as D
decimal.getcontext().prec = 60
PI = D('3.14159265358979323846264338327950288419716939937510582097494459')
EGAMMA = D('0.57721566490153286060651209008240243104215933593992359880576723')
NAMES = 'e log2e log10e pi inv_pi inv_sqrtpi ln2 ln10 sqrt2 sqrt3 inv_sqrt3 egamma phi'.split()
VALUE = dict(e=D(1).exp(), log2e=1 / D(2).ln(), log10e=1 / D(10).ln(), pi=PI, inv_pi=1 / PI, inv_sqrtpi=1 / PI.sqrt(), ln2=D(2).ln(), ln10=D(10).ln(), sqrt2=D(2).sqrt(),
             sqrt3=D(3).sqrt(), inv_sqrt3=1 / D(3).sqrt(), egamma=EGAMMA, phi=(1 + D(5).sqrt()) / 2)


def nearest(v, bits):
    """v rounded once to nearest, ties to even, in binary32 (24 bits) or binary64 (53 bits): the bits of the word."""
    p = 24 if bits == 32 else 53; e = v.adjusted() * 3322 // 1000 + 2
    while v < D(2) ** (e - 1):
        e -= 1
    while v >= D(2) ** e:
        e += 1
    m = v / D(2) ** (e - p); q = int(m.to_integral_value(decimal.ROUND_HALF_EVEN))
    if q == 1 << p:
        q, e = q >> 1, e + 1
    value = float(D(q) * D(2) ** (e - p)) if bits == 64 else None
    return struct.unpack('<Q', struct.pack('<d', value))[0] if bits == 64 else struct.unpack('<I', struct.pack('<f', float(D(q) * D(2) ** (e - p))))[0]


WANT = [nearest(VALUE[k], 32) for k in NAMES] * 2 + [nearest(VALUE[k], 64) for k in NAMES] * 2

if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(bytes(8)); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == 52 * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-1] if g.exists() else None
    got = struct.unpack('<52Q', data); digest = hashlib.sha256(data).hexdigest()
    wrong = [f'{("float", "float", "double", "double")[i // 13]} {("name", "v")[i // 13 % 2]} {NAMES[i % 13]}: {got[i]:#x}, not {WANT[i]:#x}' for i in range(52) if got[i] != WANT[i]]
    print(*wrong, sep='\n') if wrong else None
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 52 words\n{digest}\n')
    miss = bool(gold) and digest != gold
    print(f'52 constants: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(wrong)} not the nearest float or double'); sys.exit(bool(miss or wrong))
