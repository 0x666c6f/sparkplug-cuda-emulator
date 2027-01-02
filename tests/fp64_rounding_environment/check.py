"""Check CUDA FP64 ties-to-even under each ambient host rounding mode."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SIGN = 1 << 63
INF = 0x7ff0000000000000


def word(value):
    return struct.unpack('>Q', struct.pack('>d', value))[0]


def expected(bits):
    magnitude = bits & (SIGN - 1)
    if magnitude == INF:
        return bits
    if magnitude > INF:
        return None  # The CUDA Math API promises NaN, with no payload or sign contract.
    value = Fraction(struct.unpack('>d', struct.pack('>Q', magnitude))[0])
    return (bits & SIGN) | word(round(value))


def main():
    build, config, compiler = sys.argv[1:]
    retained = {}
    for line in (HERE.parent / 'whole_double/numbers.txt').read_text().splitlines():
        bits, _, _, _, nearest, *_ = line.split()
        retained[int(bits, 16)] = int(nearest, 16)

    # Additional variable-exponent neighbors are compared to an integer-rational oracle.
    magnitudes = {0, 1, (1 << 52) - 1, 1 << 52, INF - 1, INF}
    for center in (0.5, 1.5, 2.5, 3.5, 127.5, 65535.5, 2**40 + 0.5, 2**52 - 0.5):
        magnitudes.update(word(center) + delta for delta in (-1, 0, 1))
    inputs = {sign | bits for bits in magnitudes for sign in (0, SIGN)}
    inputs.update(bits for bits in retained if bits & (SIGN - 1) > INF)
    # Hardware-backed rows are explicitly distinguished from specification-only rows.
    for bits in inputs & retained.keys():
        want = expected(bits)
        assert want is None or want == retained[bits], hex(bits)

    with tempfile.TemporaryDirectory(prefix='fp64-rounding-') as tmp:
        work = Path(tmp)
        stage, moved = work / 'first', work / 'relocated package'
        subprocess.run(['cmake', '--install', build, '--config', config, '--prefix', stage],
                       stdout=subprocess.DEVNULL, check=True)
        stage.rename(moved)
        header, = moved.rglob('device_math.h')
        include = header.parent
        binary = work / 'probe'
        args = [compiler, '-std=c++17', '-frounding-math', '-fno-builtin-rint', '-fno-builtin-nearbyint',
                '-O0' if config == 'Debug' else '-O3', f'-I{include}', f'-I{include / "include"}', HERE / 'probe.cpp']
        subprocess.run([*args, '-o', binary], cwd=work, check=True)
        wrong = subprocess.run([*args, '-DWRONG_SIGNATURE', '-fsyntax-only'], cwd=work,
                               capture_output=True, text=True)
        assert wrong.returncode and 'RequiredFunction' in wrong.stderr, wrong.stderr
        output = subprocess.run([binary], input=''.join(f'{bits:016x}\n' for bits in sorted(inputs)),
                                cwd=work, text=True, capture_output=True, check=True).stdout

    seen = set()
    wrong_by_mode = Counter()
    for line in output.splitlines():
        mode, *words = line.split()
        mode = int(mode)
        bits, rint, nearby, host_rint, host_nearby = (int(value, 16) for value in words)
        assert (mode, bits) not in seen and mode in range(4) and bits in inputs
        seen.add((mode, bits))
        want = expected(bits)
        if want is None:
            assert all(value & (SIGN - 1) > INF for value in (rint, nearby)), line
        else:
            assert rint == nearby == want, line
            if (bits & (SIGN - 1)) < INF:
                wrong_by_mode[mode] += (host_rint != want) + (host_nearby != want)
        if bits in retained:
            assert rint == nearby == retained[bits], line

    assert len(seen) == 4 * len(inputs)
    assert wrong_by_mode[0] == 0 and all(wrong_by_mode[k] for k in (1, 2, 3)), wrong_by_mode
    print(f'{len(inputs)} inputs under four host rounding modes, {len(inputs & retained.keys())} retained GB10 rows')
    print(f'Wrong return signature rejected; host substitutions differ {sum(wrong_by_mode.values())} times')


if __name__ == '__main__':
    main()
