"""Replay a GB10's hypot of doubles near overflow and underflow, for close and far operands, infinities and NaNs, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/hypot_double/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with FP32 subnormals kept and as with -ftz=true, which must not matter: with the header as it is, and as controls with a
copy that has another rule. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
SCALE = "const uint64_t step = high & 0xFFC0000000000000u;"
SUM = "sum = fma_fp64(q, q, p * p);"
ROOT = "root = sum * fma_fp64(fma_fp64(rest, 0.375, 0.5), rest * r, r);"
FAULTS = {"a plain root of the scaled sum": (ROOT, "root = __builtin_sqrt(sum);"),
          "no scaling": (SCALE, "const uint64_t step = 0x3FC0000000000000u;"),
          "scaled by the larger one's own exponent": (SCALE, "const uint64_t step = high & 0x7FF0000000000000u;"),
          "the sum of two rounded squares": (SUM, "sum = q * q + p * p;"),
          "the smaller square in the fma": (SUM, "sum = fma_fp64(p, p, q * q);"),
          "one step of the root without its second term": (ROOT, "root = sum * fma_fp64(0.5, rest * r, r);"),
          "the start one place higher": ("(v >> 3) + (uint32_t(", "(v >> 3) + 1u + (uint32_t("),
          "the start one place lower": ("(v >> 3) + (uint32_t(", "(v >> 3) - 1u + (uint32_t("),
          "a NaN before infinity": ("if (low >= infinity) return bits<double>(low);", "if (low >= infinity) return bits<double>(high);"),
          "a NaN without its sign": ("return x != x ? bits<uint64_t>(x) | 0x0008000000000000u", "return x != x ? (bits<uint64_t>(x) & 0x7FFFFFFFFFFFFFFFu) | 0x0008000000000000u")}
M, INF = (1 << 63) - 1, 0x7FF << 52


def number(w): return Fraction(struct.unpack("<d", struct.pack("<Q", w))[0])


def near(x, y, z):
    """Whether z is within two places of the root of x * x + y * y, by whole fractions. Infinity: whether the root is past the largest number, or less than two places from it."""
    a, b = x & M, y & M
    if INF in (a, b): return z == INF
    square = number(a) ** 2 + number(b) ** 2
    if square == 0: return z == 0
    return (z == 0 or z <= 2 or square >= number(z - 2) ** 2) and (z + 2 >= INF or square <= number(z + 2) ** 2)


def table():
    rows = [line.split() for line in (HERE / "pairs.txt").read_text().splitlines()]
    return [(int(x, 16), int(y, 16), int(z, 16), mark) for x, y, z, mark in rows]


def replay(job):
    build, mode, fault, emu, work, pairs = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text, (old, new) = (emu / "device_math.h").read_text(), FAULTS[fault]
        if text.count(old) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    *(["-Wno-unused-variable"] if fault else []), HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for other in ([],) if fault else ([], ["wrong"], ["naive"]):
        r = subprocess.run([out / "check", HERE / "pairs.txt", *other], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = refused == total if other == ["wrong"] else 0 < refused < total if fault or other else refused == 0
        what = fault or {"": "the header", "wrong": "words made wrong", "naive": "the root of x * x + y * y"}[other[0] if other else ""]
        lines.append(f"{build} {mode}, {what}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 2 * pairs
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    numbers = [(x, y, z) for x, y, z, mark in table() if mark == "number"]
    off = sum(not near(*row) for row in numbers)
    print(f"{off} of {len(numbers)} numbers of the table are not within two places of the root")
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, len(table())) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + (off != 0)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
