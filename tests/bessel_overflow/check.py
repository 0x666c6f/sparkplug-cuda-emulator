"""Replay a GB10's cyl_bessel_i0f, cyl_bessel_i1f and y1f beside their first infinity, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/bessel_overflow/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy in which the step to infinity is
at another place. Each control has to be refused for exactly the answers that it changes, as the table itself tells. PREFIX is the include directory of an installed package, in the place of
this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
FUNCTIONS = ("cyl_bessel_i0f", "cyl_bessel_i1f", "y1f")
FIRST, INFINITY = 0x42B7CD32, 0x7F800000  # the first input that gives infinity for cyl_bessel_i0f
SHIFTS = {"each step one input early": (0, 1), "each step one input late": (1, 0)}  # the input behind the last one before the step or not, and the one whose answer it gets
FAR = "cyl_bessel_i0f infinite from 503 inputs earlier on"


def table():
    rows = [line.split() for line in (HERE / "points.txt").read_text().splitlines()]
    return {(row[0], int(row[1], 16)): [int(word, 16) for word in row[2:6]] for row in rows}, [(row[0], int(row[1], 16)) for row in rows if row[6] == "last"]


ANSWERS, STEPS = table()


def three(words, mode): return [words[k + (mode == "ftz")] for k in (0, 0, 2)]  # the answers of one input: 13.0 by two names, and 13.5


def early(name, x): return name == "cyl_bessel_i0f" and FIRST - 503 <= x & 0x7FFFFFFF < FIRST


def due(control, mode):
    if control == FAR: return sum(a != INFINITY for (name, x), words in ANSWERS.items() if early(name, x) for a in three(words, mode))
    return sum(a != b for name, x in STEPS for a, b in zip(three(ANSWERS[name, x], mode), three(ANSWERS[name, x + 1], mode)))


def moved(text, control):
    """The header with a step at another place, or None where a function is not once in it."""
    for function in FUNCTIONS:
        plain = function[:-1]
        head = f"  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float {plain}(float x) {{"
        if text.count(head) != 1: return None
        if control == FAR: new = f" if (code(abs(x)) >= 0x{FIRST - 503:X}u && code(abs(x)) < 0x{FIRST:X}u) return kInf;" if function == "cyl_bessel_i0f" else ""
        else: new = "".join(f" if (code(x) == 0x{x + SHIFTS[control][0]:08X}u) return {plain}<Toolkit>(word(0x{x + SHIFTS[control][1]:08X}u));" for name, x in STEPS if name == function)
        text = text.replace(head, head + new)
    return text


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{[*SHIFTS, FAR].index(control) if control else 'header'}")
    out.mkdir()
    if control:
        text = moved((emu / "device_math.h").read_text(), control)
        if text is None: return [f"{control}: a function is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text)
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", "-DCUDA_EMU_MATH_TOOLKIT=13000", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "points.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == 3 * len(ANSWERS) and refused == (total if wrong else due(control, mode) if control else 0)
        lines.append(f"{build} {mode}, {control or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work) for b in BUILDS for m in MODES for control in (None, *SHIFTS, FAR)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
