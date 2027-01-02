#!/usr/bin/env python3
"""Replay both double Bessel functions against their GB10 raw words.

    python3 -IB tests/cyl_bessel_i_fp64/check.py [replay|faults] [PREFIX]

PREFIX is an installed package's include directory instead of this tree's emu/.
"""
import os
import pathlib
import re
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
CAPTURE = HERE / "gb10.txt"
BUILDS = (("Debug", ["-O0", "-g"]), ("Release", ["-O3", "-DNDEBUG"]))
MODES = (("keep", []), ("ftz", ["-DCUDA_EMU_FTZ"]))
FAULTS = (
    ("i0-one-ulp",
     "static inline double cyl_bessel_i0(double x) { return emu::device_math::Fp64::bessel_i0(x); }",
     "static inline double cyl_bessel_i0(double x) { return emu::device_math::Fp64::bessel_i0(x) + 0x1p-52; }"),
    ("i1-one-ulp",
     "static inline double cyl_bessel_i1(double x) { return emu::device_math::Fp64::bessel_i1(x); }",
     "static inline double cyl_bessel_i1(double x) { return emu::device_math::Fp64::bessel_i1(x) + 0x1p-52; }"),
)


def run_build(emu, work, label, options, mutation=None, wrong=False):
    include = emu
    if mutation:
        include = pathlib.Path(work, label + "-include")
        include.mkdir()
        old, new = mutation
        text = (emu / "device_math.h").read_text()
        if text.count(old) != 1:
            raise RuntimeError(label + ": mutation place is not unique")
        (include / "device_math.h").write_text(text.replace(old, new))
    output = pathlib.Path(work, label)
    output.mkdir()
    binary = output / "check"
    command = [os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off",
               *options, f"-I{include}", f"-I{emu}", f"-I{emu / 'include'}", f"-I{HERE}",
               str(HERE / "check.cpp"), "-o", str(binary)]
    subprocess.run(command, check=True, timeout=120)
    args = [str(binary), str(CAPTURE)] + (["wrong"] if wrong else [])
    result = subprocess.run(args, check=True, stdout=subprocess.PIPE, text=True, timeout=600)
    match = re.search(r"rows=(\d+) i0_differences=(\d+) i1_differences=(\d+)", result.stdout)
    if not match:
        raise RuntimeError(label + ": no replay counts")
    counts = tuple(map(int, match.groups()))
    print(label + ": " + result.stdout.strip())
    return counts


def replay(emu, work):
    bad = 0
    for build, options in BUILDS:
        for mode, extra in MODES:
            rows, i0, i1 = run_build(emu, work, build + "-" + mode, options + extra)
            bad += i0 != 0 or i1 != 0
            if not rows:
                bad += 1
    return bad


def faults(emu, work):
    bad = 0
    rows, i0, i1 = run_build(emu, work, "reference-one-ulp", ["-O3", "-DNDEBUG"], wrong=True)
    bad += (i0 != rows or i1 != rows)
    print("reference one-ulp flip: refused" if i0 == rows and i1 == rows else "reference one-ulp flip: NOT refused")
    for name, old, new in FAULTS:
        _, i0, i1 = run_build(emu, work, name, ["-O3", "-DNDEBUG"], (old, new))
        changed = i0 if name.startswith("i0") else i1
        bad += changed == 0
        print(name + ": " + ("refused" if changed else "NOT refused"))
    return bad


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "replay"
    if mode not in ("replay", "faults"):
        raise SystemExit("usage: check.py [replay|faults] [PREFIX]")
    emu = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE.parents[1] / "emu"
    with tempfile.TemporaryDirectory() as work:
        bad = replay(emu, work) if mode == "replay" else faults(emu, work)
    print(f"{mode}: {bad} runs not as due")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
