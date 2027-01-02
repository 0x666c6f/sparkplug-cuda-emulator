"""Replay a GB10's __signbitl, __finitel, __isinfl and __isnanl of CUDA 13.0 and 13.5 for 36 words on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/long_double_class/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with copies that read
the bits in another way. Each control has to be refused for exactly the answers that it changes, as a model of the rule tells. PREFIX is the include directory of an
installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
NAMES = {"names of 13.5": [], "names of 13.0": ["-DCUDA_EMU_MATH_TOOLKIT=13000"]}  # the default, and the build that asks for 13.0
ROWS = [(int(w, 16), list(map(int, a))) for w, *a in (l.split() for l in (HERE / "words.txt").read_text().splitlines() if not l.startswith("#"))]
M64, INF = 2**64 - 1, 0x7FF0000000000000


def classes(w, new, as13=False, top=48, sub=49, glibc=False):
    """the four answers for a double word by the rule that the header follows, or by one changed part of it"""
    if new and not as13:
        f = w << 12 & M64
        if w >> 52 & 0x7FF: w = f << top & M64
        else:
            z = 64 - f.bit_length() + sub if f else 64
            w = f << z & M64 if z < 64 else 0
    a = w & ~(1 << 63)
    return [w >> 63, int(a < INF), (-1 if glibc and w >> 63 else 1) * int(a == INF), int(a > INF)]


def rule(w, **how): return classes(w, False, **how) + classes(w, True, **how)


# name: (text in the header, its replacement, the rule of the copy)
CONTROLS = {"CUDA 13.5 read as 13.0": ("  if (Toolkit == 13000) return w;", "  if (true) return w;", dict(as13=True)),
            "the last three bits of the fraction at the top, not four": ("  if (w >> 52 & 0x7FF) return f << 48;", "  if (w >> 52 & 0x7FF) return f << 49;", dict(top=49)),
            "a subnormal shifted one bit less": ("__builtin_clzll(f) + 49", "__builtin_clzll(f) + 48", dict(sub=48)),
            "glibc's -1 for an infinity with a sign": ("CUDA_EMU_CLASS(isinfl, a == infinity)", "CUDA_EMU_CLASS(isinfl, (w >> 63 ? -1 : 1) * (a == infinity))", dict(glibc=True))}


def replay(job):
    build, mode, names, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(NAMES).index(names)}-{list(CONTROLS).index(control) if control else 'header'}")
    out.mkdir()
    due = 0
    if control:
        text, (old, new, how) = (emu / "device_math.h").read_text(), CONTROLS[control]
        if text.count(old) != 1: return [f"{control}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
        due = sum(x != y for w, a in ROWS for x, y in zip(rule(w, **how), a))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *NAMES[names], *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "words.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == 8 * len(ROWS) and refused == (total if wrong else due)
        lines.append(f"{build} {mode} {names}, {control or ('answers made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else f', NOT as due ({due})'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    assert len(ROWS) == 36 and all(rule(w) == a for w, a in ROWS)  # the table is the rule
    assert all(sum(x != y for w, a in ROWS for x, y in zip(rule(w, **how), a)) for _, _, how in CONTROLS.values())  # each control changes an answer
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, n, control, emu, work) for b in BUILDS for m in MODES for n in NAMES for control in (None, *CONTROLS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
