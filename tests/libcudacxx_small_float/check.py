# SPDX-License-Identifier: Apache-2.0
"""libcu++ numeric_limits and classification of CUDA's FP8, FP6 and FP4 classes, against GB10.

    python3 -IB tests/libcudacxx_small_float/check.py CXX LIBCUDACXX [BUILD CONFIG]

LIBCUDACXX is CCCL's include folder. With BUILD and CONFIG the package of that build is installed, moved, and its headers used; else this tree's.
check.cpp is built as Debug (-O0) and Release (-O3) with nothing that switches CCCL's small-float support off. Each build must print the bytes
of gb10.txt (GB10 gate 2251, gb10.cu) and report every type as specialized. Controls that have to be refused, each by exactly the types it
removes: CCCL_DISABLE_NVFP8_SUPPORT (all six, as FP6 and FP4 build on FP8), CCCL_DISABLE_NVFP6_SUPPORT (FP6 and FP4) and
CCCL_DISABLE_NVFP4_SUPPORT (E2M1), with the limits alone, and the same three switches with classification, which must not compile.
A flipped bit of one GB10 answer must be refused too."""
import pathlib, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
FP8, FP6, FP4 = ("e4m3", "e5m2", "e8m0"), ("e2m3", "e3m2"), ("e2m1",)
SWITCHES = {"NVFP8": FP8 + FP6 + FP4, "NVFP6": FP6 + FP4, "NVFP4": FP4}


def golden():
    rows = {}
    for line in (HERE / "gb10.txt").read_text().splitlines():
        name, _, *rest = line.split()
        cut = rest.index("classes")
        rows[name] = (" ".join(rest[:cut]), rest[cut + 1])
    return rows


def parse(text):
    rows = {}
    for line in text.splitlines():
        name, _, spec, _, *rest = line.split()
        cut = rest.index("classes")
        rows[name] = (int(spec), " ".join(rest[:cut]), rest[cut + 1])
    return rows


def build(cxx, lib, emu, flags, exe):
    r = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", *flags, f"-I{emu}", f"-I{emu / 'include'}", "-isystem", lib,
                        HERE / "check.cpp", "-o", exe], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
    return r.returncode, r.stdout


def job(args):
    cxx, lib, emu, work, build_type, switch, limits_only = args
    flags = BUILDS[build_type] + ([f"-DCCCL_DISABLE_{switch}_SUPPORT"] if switch else []) + (["-DCUDA_EMU_LIMITS_ONLY"] if limits_only else [])
    exe = pathlib.Path(work, f"{build_type}-{switch or 'on'}-{'limits' if limits_only else 'all'}")
    code, log = build(cxx, lib, emu, flags, exe)
    if code:
        return args, None, log
    return args, subprocess.run([exe], stdout=subprocess.PIPE, text=True, check=True, timeout=120).stdout, log


def judge(want, args, out, log):
    _, _, _, _, build_type, switch, limits_only = args
    label = f"{build_type}, {('CCCL_DISABLE_' + switch + '_SUPPORT') if switch else 'small-float support on'}, {'limits' if limits_only else 'limits and classes'}"
    if not switch:
        if out is None:
            return f"{label}: does not compile:\n{log[-2000:]}", False
        got = parse(out)
        bad = [n for n in want if n not in got or got[n] != (1, *want[n])]
        return f"{label}: {len(want) - len(bad)} of {len(want)} types equal GB10" + (f", NOT {bad}" if bad else ""), not bad
    if not limits_only:
        return f"{label}: {'refused, does not compile' if out is None else 'compiles, NOT refused'}", out is None
    if out is None:
        return f"{label}: does not compile, NOT as due:\n{log[-2000:]}", False
    got, gone = parse(out), SWITCHES[switch]
    removed = sorted(n for n in want if got.get(n, (1,))[0] == 0 and set(got[n][1].split()) == {"00"})
    kept = sorted(n for n in want if n in got and got[n][:2] == (1, want[n][0]))
    good = removed == sorted(gone) and kept == sorted(set(want) - set(gone))
    return f"{label}: unspecialized {removed}, equal to GB10 {kept}" + ("" if good else ", NOT as due"), good


def main():
    cxx, lib = sys.argv[1], pathlib.Path(sys.argv[2]).resolve()
    want = golden()
    flipped = dict(want)
    name, (limits, classes) = next(iter(want.items()))
    flipped[name] = (limits, f"{int(classes[:2], 16) ^ 1:02x}" + classes[2:])
    with tempfile.TemporaryDirectory(prefix="small-float-limits-") as work:
        emu = HERE.parents[1] / "emu"
        if len(sys.argv) > 3:
            first, moved = pathlib.Path(work, "first"), pathlib.Path(work, "moved package")
            subprocess.run(["cmake", "--install", sys.argv[3], "--config", sys.argv[4], "--prefix", first], check=True, stdout=subprocess.DEVNULL)
            first.rename(moved)
            [header] = [h for h in moved.rglob("small_float.h") if h.parent.name != "include"]
            emu = header.parent
            if moved.resolve() not in emu.resolve().parents:
                raise SystemExit("small_float.h resolved outside the moved package")
        jobs = [(cxx, lib, emu, work, b, s, lo) for b in BUILDS for s in (None, *SWITCHES) for lo in (False, True) if s or not lo]
        with ThreadPoolExecutor(4) as pool:
            done = list(pool.map(job, jobs))
    bad = 0
    for args, out, log in done:
        line, good = judge(want, args, out, log)
        print(line)
        bad += not good
        if args[5] is None and out is not None:
            line, good = judge(flipped, args, out, log)
            print(f"  with one GB10 bit flipped: {'refused' if not good else 'NOT refused'}")
            bad += good
    print(f"{len(done)} builds, {bad} not as due")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
