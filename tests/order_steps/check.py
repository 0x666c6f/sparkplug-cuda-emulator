"""Replay a GB10's jnf and ynf of small numbers where these stop being NaN, 0 or -infinity, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/order_steps/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy in which each of these steps
comes one input early or one input late. Each control has to be refused for exactly the answers that it changes, as the table itself tells. PREFIX is the include directory of an
installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
CONTROLS = {"each step one input early": (0, 1), "each step one input late": (1, 0)}  # the input behind the last one before the step or not, and the one whose answer it gets
WAYS = {13000: 2, 13050: 1}  # so many names of a function are asked


def table():
    rows = [line.split() for line in (HERE / "points.txt").read_text().splitlines()]
    return {(int(n), int(x, 16)): [int(word, 16) for word in words] for n, x, *words in rows}


ANSWERS = table()


def kind(word):
    size = word & 0x7FFFFFFF
    return "0" if size == 0 else "subnormal" if size < 0x00800000 else "normal" if size < 0x7F800000 else "infinity" if size == 0x7F800000 else "NaN"


def steps(function, toolkit, mode):
    """The orders and last inputs before each change of kind."""
    at = 4 * (function == "yn") + 2 * (toolkit == 13050) + (mode == "ftz")
    return [(n, x) for n, x in ANSWERS if (n, x + 1) in ANSWERS and kind(ANSWERS[n, x][at]) != kind(ANSWERS[n, x + 1][at])]


def due(mode): return sum(WAYS[toolkit] * len(steps(function, toolkit, mode)) for function in ("jn", "yn") for toolkit in WAYS)


def moved(text, control, mode):
    """The header with each step at another place, or None where a function is not once in it."""
    at, like = CONTROLS[control]
    for function in ("jn", "yn"):
        head = f"  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float {function}(int n, float x) {{\n"
        if text.count(head) != 1: return None
        cases = "".join(f"    if (Toolkit == {toolkit} && n == {n} && code(x) == 0x{x + at:08X}u) return right_{function}<Toolkit>(n, word(0x{x + like:08X}u));\n"
                        for toolkit in WAYS for n, x in steps(function, toolkit, mode))
        text = text.replace(head, f"{head}{cases}    return right_{function}<Toolkit>(n, x);\n  }}\n{head.replace(function + '(', 'right_' + function + '(')}")
    return text


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(CONTROLS).index(control) if control else 'header'}")
    out.mkdir()
    if control:
        text = moved((emu / "device_math.h").read_text(), control, mode)
        if text is None: return [f"{control}: a function is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text)
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", "-DCUDA_EMU_MATH_TOOLKIT=13000", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "points.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == 6 * len(ANSWERS) and refused == (total if wrong else due(mode) if control else 0)
        lines.append(f"{build} {mode}, {control or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    assert all(due(mode) for mode in MODES)
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work) for b in BUILDS for m in MODES for control in (None, *CONTROLS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
