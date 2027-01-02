"""Replay a GB10's hypot of doubles where a plain square overflows or gets subnormal and the length does not, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/hypot_double_scale/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with FP32 subnormals kept and as with -ftz=true, which must not matter: with the header as it is, and as controls with
a copy that takes plain squares, everywhere or on one side of a bound alone. Each control has to be refused for exactly the answers that it changes by the arithmetic of whole
fractions. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from math import isqrt

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
SCALE = "  const uint64_t step = high & 0xFFC0000000000000u;\n"
END = "  return bits<double>(step | 0x0010000000000000u) * root;\n"
M, INF, TOP = (1 << 63) - 1, 0x7FF << 52, 0x7FE << 52
# Where the larger number, by its exponent, gets plain squares
PLAIN = {"plain squares": (0, 0x7FF), "a scale from 2^513 on": (0x5FF, 0x600), "plain squares up to 2^512, though the sum overflows": (0x5FE, 0x5FF),
         "plain squares down to 2^-512": (0x1FF, 0x200), "plain squares from 2^-513 to 2^-512": (0x1FE, 0x1FF), "plain squares from 2^-511 on, though the smaller one is subnormal": (0x200, 0x201)}
FAULTS = {name: (SCALE, f"  if (high >> 52 >= {a}u && high >> 52 < {b}u) {{ const double l = bits<double>(low), h = bits<double>(high); return __builtin_sqrt(__builtin_fma(h, h, l * l)); }}\n{SCALE}")
          for name, (a, b) in PLAIN.items()}
OVER = "infinity from 2^1023 on"
FAULTS[OVER] = (END, f"  if (high < {TOP}u && bits<double>(step | 0x0010000000000000u) * root >= 0x1p1023) return bits<double>(infinity);\n{END}")


def number(w): return Fraction(struct.unpack("<d", struct.pack("<Q", w & M))[0])


def near(v):
    """A whole fraction that is not negative as the nearest double, a tie to the even one; None for infinity."""
    if v == 0: return v
    e = v.numerator.bit_length() - v.denominator.bit_length()
    if Fraction(2)**e > v: e -= 1
    unit = Fraction(2)**max(e - 52, -1074)
    r = round(v / unit) * unit
    return r if r < 2**1024 else None


def root(v):
    """The square root, rounded once: cut to far more places than a double has, with the last one set for what was lost."""
    n = v * 2**2400
    r = isqrt(int(n))
    return near(Fraction(2 * r + (r * r != n), 2**1201))


def plain(x, y):
    a, b = sorted((number(x), number(y)))
    low = near(a * a)
    total = None if low is None else near(b * b + low)
    return None if total is None else root(total)


def table(): return [[int(v, 16) for v in line.split()[:3]] for line in (HERE / "pairs.txt").read_text().splitlines()]


def due(rows, fault):
    if fault == OVER: return 2 * sum(z >= TOP > max(x & M, y & M) for x, y, z in rows)
    a, b = PLAIN[fault]
    return 2 * sum(a <= max(x & M, y & M) >> 52 < b and plain(x, y) != number(z) for x, y, z in rows)  # hypot and std::hypot


def replay(job):
    build, mode, fault, emu, work, exact, total = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text, (old, new) = (emu / "device_math.h").read_text(), FAULTS[fault]
        if text.count(old) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], *(["-Wno-type-limits"] if fault else []),
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "pairs.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, asked, _ = r.stdout.split()
        refused, asked = int(refused), int(asked)
        good = refused == asked if wrong else refused == exact[fault] > 0 if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}")
        bad += not good or asked != total
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows = table()
    off = [abs(z - struct.unpack("<Q", struct.pack("<d", float(root(number(x)**2 + number(y)**2))))[0]) for x, y, z in rows]
    print(f"{off.count(0)} of {len(off)} words of the table are the length rounded once, {sum(v > 2 for v in off)} are more than two places off")
    exact = {fault: due(rows, fault) for fault in FAULTS}
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, exact, 2 * len(rows)) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + (max(off) > 2)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
