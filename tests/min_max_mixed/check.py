"""Compare min and max of two numbers of different types up to an int with a GB10's, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/min_max_mixed/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), with cuda_emu.h alone and with device_math.h behind it and before it: with the headers as they are, and as controls with a copy that converts
wrongly. char has no sign, as where the GB10's words were made. Each control has to be refused for exactly the calls that it changes. PREFIX is the include directory of an installed package, in the
place of this tree's emu/."""
import hashlib, os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
CALLS = [(digest, *call.split(", ")) for digest, call in (line.split(maxsplit=1) for line in (HERE / "golden.txt").read_text().splitlines())]
ORDERS = ("cuda_emu.h", "cuda_emu.h, device_math.h", "device_math.h, cuda_emu.h")
MIN = "  using T = decltype(a + b);\n"
MAX = "CUDA_EMU_MATH_ORDER(max, >)\n"
# name: the header, its text, the new one, and whether that changes a call
FAULTS = {"min of a narrow number and an unsigned one compared as int": ("cuda_emu.h", MIN, "  using T = std::conditional_t<(sizeof(A) < 4 || sizeof(B) < 4), int, decltype(a + b)>;\n",
                                                                       lambda f, a, b: f == "min" and "unsigned" in (a, b) and "int" not in (a, b)),
          "max of a short and an unsigned number compared as int": ("device_math.h", MAX, MAX + "static inline unsigned max(short a, unsigned b) { return unsigned(max(int(a), int(b))); }\n",
                                                                  lambda f, a, b: (f, a, b) == ("max", "short", "unsigned")),
          "min of two narrow types in the first of them": ("cuda_emu.h", "decltype(A() + B())> {};", "std::conditional_t<(sizeof(A) < 4 && sizeof(B) < 4), A, decltype(A() + B())>> {};",
                                                         lambda f, a, b: f == "min" and not {"int", "unsigned"} & {a, b})}
SIZE = 8 << 10


def replay(job):
    build, order, fault, emu, work = job
    out = pathlib.Path(work, f"{build}-{order}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        header, old, new, _ = FAULTS[fault]
        text = (emu / header).read_text()
        if text.count(old) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        # rounding.h includes cuda_emu.h by a sibling path, including when device_math.h is read first.
        for name in ("cuda_emu.h", "device_math.h", "rounding.h"):
            (out / name).write_bytes((emu / name).read_bytes())
        (out / header).write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-funsigned-char", "-Wall", "-Wextra", "-ffp-contract=off", f"-DORDER={order}", *BUILDS[build], f"-I{out}", f"-I{emu}",
                    f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check", "-pthread"], check=True, timeout=150, stderr=subprocess.DEVNULL if fault else None)
    data = subprocess.run([out / "check"], stdout=subprocess.PIPE, check=True, timeout=60).stdout
    calls = [call for call in CALLS if order or call[1] == "min"]
    wrong = [call[1:] for k, call in enumerate(calls) if hashlib.sha256(data[k * SIZE:k * SIZE + SIZE]).hexdigest() != call[0]]
    due = [call[1:] for call in calls if fault and FAULTS[fault][3](*call[1:])]
    good = wrong == due and len(data) == SIZE * len(calls)
    return [f"{build}, {ORDERS[order]}, {fault or 'the header'}: {len(wrong)} of {len(calls)} calls refused{'' if good else f', NOT as due: {wrong}'}"], not good


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, order, fault, emu, work) for b in BUILDS for order in range(3) for fault in (None, *FAULTS) if order or not fault or FAULTS[fault][0] == "cuda_emu.h"]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
