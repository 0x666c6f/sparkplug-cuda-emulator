# SPDX-License-Identifier: Apache-2.0
"""cuda::std math of __half and __nv_bfloat16 from libcu++, against GB10, one group of functions per test.

    python3 -IB tests/libcudacxx_half_math/check.py GROUP CXX LIBCUDACXX SIMULATOR
    python3 -IB tests/libcudacxx_half_math/check.py GROUP CXX LIBCUDACXX BUILD CONFIG

gb10.cu is unchanged CUDA source; built as C++ with the emulator's headers and plain libcu++ includes, and linked with the simulator library
SIMULATOR (libcu++'s FP32 math in kernels is in it, emu/cccl_math.cpp), it runs the code that a kernel runs on the emulator. For every 16-bit
input (and fixed second and third operands) it prints a digest per function and type; those of GROUP must equal gb10.json (GB10, gpuq jobs
2573 and 2581) for both types, in Debug (-O0) and Release (-O3). With BUILD and CONFIG the package of that build is installed, moved, and its
headers and its simulator library used. Controls that must be refused: the build with CCCL_DISABLE_FP16_SUPPORT and CCCL_DISABLE_BF16_SUPPORT
(it stops in the compiler, not in the link), and one changed bit in the answers of each function of GROUP, for that function and type alone."""
import json, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
TYPES = ("half", "bf16")
GROUPS = {
    "rounding": ("ceil", "floor", "trunc", "round", "rint", "nearbyint", "frexp", "modf", "sqrt"),
    "elementary": ("acos", "acosh", "atanh", "cbrt", "cos", "cosh", "erf", "exp", "expm1", "log", "log1p", "log2", "sin", "tanh"),
    "operands": ("ldexp", "scalbn", "scalbln", "fdim", "fmod", "nextafter", "remainder", "fma", "hypot3"),
}
GOLDEN = json.loads((HERE / "gb10.json").read_text())["functions"]


def parse(text):
    return {(f, t): (int(n), h) for f, t, n, h in (line.split() for line in text.splitlines())}


def wrong(got, names):
    return [(f, t) for f in names for t in TYPES if got.get((f, t)) != (GOLDEN[f][t]["answers"], GOLDEN[f][t]["fnv1a64"])]


def job(args):
    cxx, lib, emu, sim, work, build, off = args
    exe = pathlib.Path(work, f"{build}-{'off' if off else 'on'}")
    flags = BUILDS[build] + (["-DCCCL_DISABLE_FP16_SUPPORT", "-DCCCL_DISABLE_BF16_SUPPORT"] if off else [])
    r = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", *flags, f"-I{emu}", f"-I{emu / 'include'}", "-isystem", lib,
                        "-x", "c++", HERE / "gb10.cu", "-x", "none", sim, "-pthread", "-ldl", "-latomic", "-o", exe], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
    if r.returncode:
        return args, None, r.stdout
    return args, subprocess.run([exe], stdout=subprocess.PIPE, text=True, check=True, timeout=600).stdout, ""


def main():
    if len(sys.argv) not in (5, 6):
        sys.exit(__doc__)
    group, cxx, lib = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]).resolve()
    names = GROUPS[group]
    with tempfile.TemporaryDirectory(prefix="half-math-") as work:
        emu = HERE.parents[1] / "emu"
        if len(sys.argv) == 5:
            sim = pathlib.Path(sys.argv[4]).resolve()
        else:
            first, moved = pathlib.Path(work, "first"), pathlib.Path(work, "moved package")
            subprocess.run(["cmake", "--install", sys.argv[4], "--config", sys.argv[5], "--prefix", first], check=True, stdout=subprocess.DEVNULL)
            first.rename(moved)
            [header] = [h for h in moved.rglob("small_float.h") if h.parent.name != "include"]
            emu = header.parent
            if moved.resolve() not in emu.resolve().parents:
                raise SystemExit("small_float.h resolved outside the moved package")
            [sim] = moved.rglob("libcuda_emulator_sim.a")
            if moved.resolve() not in sim.resolve().parents:
                raise SystemExit("libcuda_emulator_sim.a resolved outside the moved package")
        with ThreadPoolExecutor(4) as pool:
            done = list(pool.map(job, [(cxx, lib, emu, sim, work, b, off) for b in BUILDS for off in (False, True)]))
    bad = 0
    for (_, _, _, _, _, build, off), out, log in done:
        if off:
            good = out is None and "undefined reference" not in log
            state = "refused, does not compile" if good else "stops only in the link, NOT refused" if out is None else "compiles, NOT refused"
            print(f"{build}, CCCL_DISABLE_FP16_SUPPORT and _BF16_: {state}")
        elif out is None:
            good = False
            print(f"{build}: does not compile:\n{log[-3000:]}")
        else:
            got = parse(out)
            miss = wrong(got, names)
            good = not miss
            print(f"{build}: {2 * len(names) - len(miss)} of {2 * len(names)} functions and types of '{group}' equal GB10" + (f", NOT {miss}" if miss else ""))
            refused = 0
            for f in names:
                for t in TYPES:
                    n, h = got[(f, t)]
                    flipped = dict(got)
                    flipped[(f, t)] = (n, f"{int(h, 16) ^ 1:016x}")
                    # refused: the changed function and type is judged wrong, and nothing else is judged other than without the change
                    if (f, t) in miss or set(wrong(flipped, names)) != set(miss) | {(f, t)}:
                        good = False
                        print(f"  {f} {t}: a changed bit was NOT refused" + (" (it is not equal to GB10 without the change)" if (f, t) in miss else ""))
                    else:
                        refused += 1
            print(f"  a changed bit refused for {refused} of {2 * len(names)}")
        bad += not good
    print(f"{len(done)} builds, {bad} not as due")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
