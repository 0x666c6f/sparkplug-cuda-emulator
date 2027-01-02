# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the one word that cfloat.cu does not read. check.py FILE holds its 25 words to gb10.txt, and to the values that
C++ and IEEE 754 give for these macros on a GB10 and a 64-bit host. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, struct, sys
NAMES = ['FLT_RADIX', 'FLT_MANT_DIG', 'DBL_MANT_DIG', 'FLT_DIG', 'DBL_DIG', 'FLT_MIN_EXP', 'DBL_MIN_EXP', 'FLT_MIN_10_EXP', 'DBL_MIN_10_EXP', 'FLT_MAX_EXP', 'DBL_MAX_EXP', 'FLT_MAX_10_EXP', 'DBL_MAX_10_EXP', 'FLT_DECIMAL_DIG', 'DBL_DECIMAL_DIG', 'FLT_HAS_SUBNORM', 'DBL_HAS_SUBNORM', 'FLT_MAX', 'FLT_MIN', 'FLT_EPSILON', 'FLT_TRUE_MIN', 'DBL_MAX', 'DBL_MIN', 'DBL_EPSILON', 'DBL_TRUE_MIN']
WANT = ['0x2', '0x18', '0x35', '0x6', '0xf', '0xffffffffffffff83', '0xfffffffffffffc03', '0xffffffffffffffdb', '0xfffffffffffffecd', '0x80', '0x400', '0x26', '0x134', '0x9', '0x11', '0x1', '0x1', '0x7f7fffff', '0x800000', '0x34000000', '0x1', '0x7fefffffffffffff', '0x10000000000000', '0x3cb0000000000000', '0x1']
WANT = [int(w, 16) for w in WANT]

if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(bytes(8)); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == 8 * len(NAMES), len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-1] if g.exists() else None
    got = struct.unpack(f'<{len(NAMES)}Q', data); digest = hashlib.sha256(data).hexdigest()
    wrong = [f'{n}: {v:#x}, not {w:#x}' for n, v, w in zip(NAMES, got, WANT) if v != w]
    print(*wrong, sep='\n') if wrong else None
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the {len(NAMES)} words\n{digest}\n')
    miss = bool(gold) and digest != gold
    print(f'{len(NAMES)} macros: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(wrong)} not as C++ says'); sys.exit(bool(miss or wrong))
