"""Replay a GB10's jnf for orders above 2,000, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/jn_large_order/check.py [PREFIX]

It builds check.cpp as Release (-O3) for all orders and as Debug (-O0) for those below 2^24, each with subnormals kept and as with -ftz=true, and as controls Release with a copy of the header in which one CUDA
multiplies the order as the other does, or the answer is that of the order below. Each control has to be refused for exactly the answers that it changes, as the table itself tells. PREFIX is the include
directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": (["-O0", "-g"], 1 << 24), "Release": (["-O3", "-DNDEBUG"], 2**31 - 1)}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
ROWS = [(int(n), a, b) for n, _, a, b in map(str.split, (HERE / "points.txt").read_text().splitlines())]
APART = sum(a != b for _, a, b in ROWS)
ROOT = "Toolkit == 13050 ? float(uint64_t(n) * 40u) : float(uint32_t(n) * 40u)"
# name: the text in the header, the one in its place, and the number of answers that change
CONTROLS = {"13.0 multiplies in 64 bits": (ROOT, "float(uint64_t(n) * 40u)", APART), "13.5 multiplies in 32 bits": (ROOT, "float(uint32_t(n) * 40u)", APART),
            "the order below": ("if (k - 1 == uint32_t(n)) found = at;", "if (k == uint32_t(n)) found = at;", 2 * len(ROWS))}
UP = "for (int k = 1; k < n; ++k) {\n        const float next = fma(mul(at, float(k)), t, neg(before));"


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(CONTROLS).index(control) if control else 'header'}")
    out.mkdir()
    options, most = BUILDS[build]
    if control:
        text, (old, new, due) = (emu / "device_math.h").read_text(), CONTROLS[control]
        changes = [(old, new), (UP, UP.replace("k < n", "k < n - 1"))] if control == "the order below" else [(old, new)]
        for old, new in changes:
            if text.count(old) != 1: return f"{control}: its place is not once in the header, so the control has to be written anew", 1
            text = text.replace(old, new)
        (out / "device_math.h").write_text(text)
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", "-DCUDA_EMU_MATH_TOOLKIT=13000", *options, *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    r = subprocess.run([out / "check", HERE / "points.txt", str(most)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=200)
    refused, total, turned = (int(r.stdout.split()[k]) for k in (0, 2, 4))
    answers = 2 * sum(n <= most for n, _, _ in ROWS)
    good = total == answers and refused == (due if control else 0) and (control or turned == total)
    return f"{build} {mode}, {control or 'the header'}: {r.stdout.strip()}{'' if good else ', NOT as due'}", not good


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    assert len(ROWS) == 12 and APART == 2
    jobs = [("Release", "keep", control) for control in CONTROLS] + [(b, m, None) for b in BUILDS for m in MODES]
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(*job, emu, work) for job in jobs]))
    for line, _ in done: print(line)
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
