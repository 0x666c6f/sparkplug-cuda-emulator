# SPDX-License-Identifier: Apache-2.0
"""libcu++ bit_cast, fabs, abs and copysign of CUDA's FP8, FP6 and FP4 classes, against GB10.

    python3 -IB tests/libcudacxx_small_float_cmath/check.py CXX LIBCUDACXX [BUILD CONFIG]

LIBCUDACXX is CCCL's include folder. With BUILD and CONFIG the package of that build is installed, moved, and its headers used; else this tree's.
gb10.cu is unchanged CUDA source; it is built as C++ in Debug (-O0) and Release (-O3). For each of the six types it prints bit_cast, fabs and abs
of every storage value and copysign of every pair; the SHA-256 of each type's bytes must equal gb10.json (GB10, gpuq job 2524). Controls that
must be refused: CCCL_DISABLE_NVFP8_SUPPORT, CCCL_DISABLE_NVFP6_SUPPORT and CCCL_DISABLE_NVFP4_SUPPORT (the build stops), and one bit changed
in the answers of each type."""
from hashlib import sha256
import json, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
SWITCHES = ("NVFP8", "NVFP6", "NVFP4")
GOLDEN = json.loads((HERE / "gb10.json").read_text())["types"]


def judge(text):
    """The types whose answers differ from GB10, or None if every one of the six is equal."""
    seen = {}
    for line in text.splitlines():
        name, count, data = line.split()
        seen[name] = (int(count), sha256(bytes.fromhex(data)).hexdigest())
    bad = sorted(n for n, g in GOLDEN.items() if seen.get(n) != (g["values"], g["sha256"]))
    return bad or None


def job(args):
    cxx, lib, emu, work, build, switch = args
    exe = pathlib.Path(work, f"{build}-{switch or 'on'}")
    flags = BUILDS[build] + ([f"-DCCCL_DISABLE_{switch}_SUPPORT"] if switch else [])
    r = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", *flags, f"-I{emu}", f"-I{emu / 'include'}", "-isystem", lib,
                        "-x", "c++", HERE / "gb10.cu", "-x", "none", "-o", exe], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
    if r.returncode:
        return args, None, r.stdout
    return args, subprocess.run([exe], stdout=subprocess.PIPE, text=True, check=True, timeout=300).stdout, ""


def main():
    cxx, lib = sys.argv[1], pathlib.Path(sys.argv[2]).resolve()
    bad = 0
    with tempfile.TemporaryDirectory(prefix="small-float-cmath-") as work:
        emu = HERE.parents[1] / "emu"
        if len(sys.argv) > 3:
            first, moved = pathlib.Path(work, "first"), pathlib.Path(work, "moved package")
            subprocess.run(["cmake", "--install", sys.argv[3], "--config", sys.argv[4], "--prefix", first], check=True, stdout=subprocess.DEVNULL)
            first.rename(moved)
            [header] = [h for h in moved.rglob("small_float.h") if h.parent.name != "include"]
            emu = header.parent
            if moved.resolve() not in emu.resolve().parents:
                raise SystemExit("small_float.h resolved outside the moved package")
        with ThreadPoolExecutor(4) as pool:
            done = list(pool.map(job, [(cxx, lib, emu, work, b, s) for b in BUILDS for s in (None, *SWITCHES)]))
    for (_, _, _, _, build, switch), out, log in done:
        if switch:
            good = out is None
            print(f"{build}, CCCL_DISABLE_{switch}_SUPPORT: {'refused, does not compile' if good else 'compiles, NOT refused'}")
        elif out is None:
            good = False
            print(f"{build}: does not compile:\n{log[-3000:]}")
        else:
            wrong = judge(out)
            good = wrong is None
            print(f"{build}: {len(GOLDEN) - len(wrong or [])} of {len(GOLDEN)} types equal GB10" + (f", NOT {wrong}" if wrong else ""))
            lines = out.splitlines()
            for i, line in enumerate(lines):  # one bit changed in the answers of each type must be refused
                name, count, data = line.split()
                flipped = lines[:i] + [f"{name} {count} {int(data[:2], 16) ^ 1:02x}{data[2:]}"] + lines[i + 1:]
                if judge("\n".join(flipped)) != [name]:
                    good = False
                    print(f"  {name}: one changed bit was NOT refused")
            print(f"  one changed bit refused for each of {len(lines)} types")
        bad += not good
    print(f"{len(done)} builds, {bad} not as due")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
