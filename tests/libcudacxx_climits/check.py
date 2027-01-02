# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the one word that climits.cu does not read. check.py FILE holds its 16 words to gb10.txt, and to the values that
C++ and IEEE 754 give for these macros on a GB10 and a 64-bit host. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, struct, sys
NAMES = ['CHAR_BIT', 'SCHAR_MIN', 'SCHAR_MAX', 'UCHAR_MAX', 'SHRT_MIN', 'SHRT_MAX', 'USHRT_MAX', 'INT_MIN', 'INT_MAX', 'UINT_MAX', 'LONG_MIN', 'LONG_MAX', 'ULONG_MAX', 'LLONG_MIN', 'LLONG_MAX', 'ULLONG_MAX']
WANT = ['0x8', '0xffffffffffffff80', '0x7f', '0xff', '0xffffffffffff8000', '0x7fff', '0xffff', '0xffffffff80000000', '0x7fffffff', '0xffffffff', '0x8000000000000000', '0x7fffffffffffffff', '0xffffffffffffffff', '0x8000000000000000', '0x7fffffffffffffff', '0xffffffffffffffff']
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
