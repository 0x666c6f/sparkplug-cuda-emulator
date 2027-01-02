"""Replay a GB10's expm1f where its answers near -1 and first are -1, and first are infinity, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/expm1_steps/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that gives -1 or infinity at another
place. Each control has to be refused for exactly the inputs that it changes, as the table itself tells. PREFIX is the include directory of an installed package, in the place of this
tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
LINE = "  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float expm1(float x) {\n"
ONE, FIRST = 0xBF800000, 0xC187DB5B  # -1, and the first input that gives it
BEFORE = ONE - 1
OVER = 0x42B17218  # the first input that gives infinity
# name: the function, with r as the right answer, and which answers it changes: the words of x and of the right answer, and the mark. The words of negative numbers grow away from 0
FAULTS = {"-1 from one input earlier on": ("code(x) == 0xC187DB5Au ? -1.0f : r", lambda x, right, mark: x == FIRST - 1),
          "-1 from 900 inputs earlier on": ("code(x) >= 0xC187DB5Bu - 900u && code(x) < 0xFF800000u ? -1.0f : r", lambda x, right, mark: FIRST - 900 <= x and right != ONE),
          "-1 one input late": ("code(x) == 0xC187DB5Bu ? -0x1.fffffep-1f : r", lambda x, right, mark: x == FIRST),
          "-1 only 3000 inputs later": ("code(x) >= 0xC187DB5Bu && code(x) < 0xC187DB5Bu + 3000u ? -0x1.fffffep-1f : r", lambda x, right, mark: FIRST <= x < FIRST + 3000),
          "e^x - 1 rounded once": ("float(::expm1(double(x)))", lambda x, right, mark: mark == "gb10"),
          "infinity from one input earlier on": ("code(x) == 0x42B17217u ? kInf : r", lambda x, right, mark: x == OVER - 1),
          "infinity from 1859 inputs earlier on": ("code(x) >= 0x42B17218u - 1859u && code(x) < 0x42B17218u ? kInf : r", lambda x, right, mark: OVER - 1859 <= x < OVER),
          "infinity only 2237 inputs later": ("code(x) >= 0x42B17218u && code(x) < 0x42B17218u + 2237u ? 0x1.fffffep+127f : r", lambda x, right, mark: OVER <= x < OVER + 2237),
          "never -1 but for -infinity": ("r == -1.0f && abs(x) != kInf ? -0x1.fffffep-1f : r", lambda x, right, mark: right == ONE and x != 0xFF800000)}


def table(): return [(int(x, 16), int(right, 16), mark) for x, right, mark in map(str.split, (HERE / "numbers.txt").read_text().splitlines())]


def replay(job):
    build, mode, fault, emu, work, due, total = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text = (emu / "device_math.h").read_text()
        if text.count(LINE) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        new = LINE + f"    [[maybe_unused]] const float r = right_expm1<Toolkit>(x);\n    return {FAULTS[fault][0]};\n  }}\n" + LINE.replace("expm1", "right_expm1")
        (out / "device_math.h").write_text(text.replace(LINE, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", "-DCUDA_EMU_MATH_TOOLKIT=13000", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "numbers.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, asked, _ = r.stdout.split()
        refused, asked = int(refused), int(asked)
        good = asked == total and refused == (asked if wrong else due[fault] if fault else 0)
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows = table()
    due = {name: 4 * sum(changes(*row) for row in rows) for name, (_, changes) in FAULTS.items()}  # by three names, and for CUDA 13.5
    assert all(due.values())
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, due, 4 * len(rows)) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
