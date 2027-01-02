"""Replay a GB10's cyl_bessel_i1f at three steps behind the first one, for CUDA 13.0 and 13.5, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/bessel_i1_steps/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy in which each step comes one
input earlier or later, or which rounds the exact value once. Each control has to be refused for exactly the answers that it changes, as the table itself tells. PREFIX is the include
directory of an installed package, in the place of this tree's emu/."""
import fractions, os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
LINE = "  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float cyl_bessel_i1(float x) {\n"
ROWS = [line.split() for line in (HERE / "points.txt").read_text().splitlines()]
ANSWERS = {int(x, 16): (int(a, 16), int(b, 16)) for x, a, b, _ in ROWS}
LAST = [int(x, 16) for x, _, _, mark in ROWS if mark == "last"]  # before a step


def exact(x):
    """I1(x) rounded once, from its series."""
    half = fractions.Fraction(struct.unpack("<f", struct.pack("<I", x & 0x7FFFFFFF))[0]) / 2
    term, v, power = half, fractions.Fraction(0), 0
    for k in range(1, 60):
        v += term
        term = fractions.Fraction(round(term * half * half / (k * (k + 1)) * 2**200), 2**200)
    while v >= 2: v, power = v / 2, power + 1
    while v < 1: v, power = v * 2, power - 1
    return x & 0x80000000 | (power + 126 << 23) + round(v * (1 << 23))


# name: the inputs with other answers, and those of both functions
CONTROLS = {"each step one input early": {x: ANSWERS[x + 1] for x in LAST}, "each step one input late": {x + 1: ANSWERS[x] for x in LAST},
            "the exact value rounded once": {x: (exact(x), exact(x)) for x, answers in ANSWERS.items() if answers != (exact(x), exact(x))}}


def due(control): return sum(ways * (new[k] != ANSWERS[x][k]) for x, new in CONTROLS[control].items() for k, ways in ((0, 2), (1, 1)))


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(CONTROLS).index(control) if control else 'header'}")
    out.mkdir()
    if control:
        text = (emu / "device_math.h").read_text()
        if text.count(LINE) != 1: return [f"{control}: its place is not once in the header, so the control has to be written anew"], 1
        new = "".join(f"    if (code(x) == 0x{x:08X}u) return word(Toolkit == 13050 ? 0x{b:08X}u : 0x{a:08X}u);\n" for x, (a, b) in CONTROLS[control].items())
        (out / "device_math.h").write_text(text.replace(LINE, LINE + new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", "-DCUDA_EMU_MATH_TOOLKIT=13000", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "points.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == 3 * len(ANSWERS) and refused == (total if wrong else due(control) if control else 0)
        lines.append(f"{build} {mode}, {control or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    assert len(ANSWERS) == 48 and len(LAST) == 6 and all(map(due, CONTROLS))
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work) for b in BUILDS for m in MODES for control in (None, *CONTROLS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
