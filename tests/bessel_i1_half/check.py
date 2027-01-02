"""Replay a GB10's cyl_bessel_i1f where the answer for a small number first is not its half, for CUDA 13.0 and 13.5, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/bessel_i1_half/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy in which that place is one input
earlier or later, or never comes. Each control has to be refused for exactly the answers that it changes, as the table itself tells. PREFIX is the include directory of an installed package,
in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
LINE = "  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float cyl_bessel_i1(float x) {\n"
FIRST = 0x3A214518  # from here on the answer is the number behind x / 2
CONTROLS = {"one input early": FIRST - 1, "one input late": FIRST + 1, "x / 2 throughout": FIRST + 0x100}
ROWS = [tuple(int(word, 16) for word in line.split()) for line in (HERE / "points.txt").read_text().splitlines()]


def rule(x, first):
    """Near here, with the sign of x: its half, or the next number away from 0."""
    return x - (1 << 23) + (x & 0x7FFFFFFF >= first)


def due(control): return sum(ways * (rule(x, CONTROLS[control]) != row[k]) for x, *row in ROWS for k, ways in ((0, 2), (1, 1)))


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(CONTROLS).index(control) if control else 'header'}")
    out.mkdir()
    if control:
        text = (emu / "device_math.h").read_text()
        if text.count(LINE) != 1: return [f"{control}: its place is not once in the header, so the control has to be written anew"], 1
        new = (f"    const uint32_t size = code(x) & 0x7FFFFFFFu;\n    if (size >> 8 == 0x{FIRST >> 8:X}u) return word(code(x) - 0x800000u + uint32_t(size >= 0x{CONTROLS[control]:X}u));\n")
        (out / "device_math.h").write_text(text.replace(LINE, LINE + new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", "-DCUDA_EMU_MATH_TOOLKIT=13000", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "points.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == 3 * len(ROWS) and refused == (total if wrong else due(control) if control else 0)
        lines.append(f"{build} {mode}, {control or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    assert len(ROWS) == 16 and all(rule(x, FIRST) == a == b for x, a, b in ROWS) and all(map(due, CONTROLS))
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work) for b in BUILDS for m in MODES for control in (None, *CONTROLS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
