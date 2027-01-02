# SPDX-License-Identifier: Apache-2.0
"""Replay a GB10's comparisons of two numbers of different types by cuda::std, and its classes of a double, on the CPU.

    python3 -IB tests/libcudacxx_mixed_compare/check.py LIBCUDACXX [BUILD CONFIG]

LIBCUDACXX is a toolkit's include/cccl. With BUILD and CONFIG it installs the package of that build, moves it, and takes the headers from there, else from this tree.
It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true, and with controls that have to be refused for exactly the answers that they change."""
import os, pathlib, re, shutil, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
LEAST = 2.0 ** -126
NONE, FLOAT = lambda v, kind, side: v, lambda v, kind, side: 0.0 if kind == "float" and abs(v) < LEAST else v
# Changes to traits.h, all with -ftz=true: old, new, and what the function then makes of an operand. late: right for two floats, too late for a float that becomes a double
OPERAND = "value(cuda_emu_ftz_operand(static_cast<T>(cuda_emu_ftz_operand(x))))"
FAULTS = {"no flush at all": (OPERAND, "value(static_cast<T>(x))", NONE),
          "a flush behind the cast alone": (OPERAND, "value(cuda_emu_ftz_operand(static_cast<T>(x)))", "late"),
          "a small double as 0 too": ("template <class T> constexpr T cuda_emu_ftz_operand(T x) { return x; }",
                                      "constexpr double cuda_emu_ftz_operand(double x) { return x > -0x1p-126 && x < 0x1p-126 ? 0.0 : x; }\ntemplate <class T> constexpr T cuda_emu_ftz_operand(T x) { return x; }",
                                      lambda v, kind, side: 0.0 if abs(v) < LEAST else v),
          "2^-126 as 0": ("x < 0x1p-126f ?", "x <= 0x1p-126f ?", lambda v, kind, side: 0.0 if kind == "float" and (abs(v) < LEAST or v == LEAST) else v)}


def operands():
    text = (HERE / "operands.h").read_text()
    words = lambda name: [int(w, 16) for w in re.findall(r"0x[0-9A-F]+", re.search(name + r"\[\] = \{(.*?)\}", text, re.S).group(1))]
    return {"float": [struct.unpack("<f", struct.pack("<I", w))[0] for w in words("kFloats")], "double": [struct.unpack("<d", struct.pack("<Q", w))[0] for w in words("kDoubles")],
            "int": [w - (w >> 31 << 32) for w in words("kInts")]}


def answers(x, y, question, flush, numbers):
    """By the definition: Python compares a float, a double and an int as the numbers that they are."""
    out = []
    for a in numbers[x]:
        for b in numbers[y]:
            if a != a or b != b: out.append(question == "isunordered"); continue
            f = (FLOAT if "double" not in (x, y) and "int" not in (x, y) else NONE) if flush == "late" else flush
            p, q = f(a, x, 0), f(b, y, 1)
            out.append({"isgreater": p > q, "isgreaterequal": p >= q, "isless": p < q, "islessequal": p <= q, "islessgreater": p != q, "isunordered": False}[question])
    return "".join(str(int(v)) for v in out)


def classes(question, numbers):
    kinds = [0 if v != v else 1 if abs(v) == float("inf") else 2 if v == 0 else 3 if abs(v) < 2.0 ** -1022 else 4 for v in numbers]
    signs = [struct.pack(">d", v)[0] >> 7 for v in numbers]
    return "".join(str(int(v)) for v in {"fpclassify": kinds, "isnormal": [k == 4 for k in kinds], "isnan": [k == 0 for k in kinds], "isinf": [k == 1 for k in kinds],
                                         "isfinite": [k > 1 for k in kinds], "signbit": signs}[question])


def table():
    rows = {m: {} for m in MODES}
    for mode, x, y, question, a in map(str.split, (HERE / "answers.txt").read_text().splitlines()): rows[mode][x, y, question] = a if y == "-" else format(int(a, 16), "0784b")
    return rows


def replay(job):
    build, mode, fault, emu, lib, work, want, due = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'headers'}")
    out.mkdir()
    if fault:
        shutil.copytree(emu, out / "emu")
        emu = out / "emu"
        file = emu / "include/cuda/std/__cmath/traits.h"
        text = file.read_text()
        if text.count(FAULTS[fault][0]) != 1: return f"{fault}: its place is not once in traits.h, so the control has to be written anew", 1
        file.write_text(text.replace(*FAULTS[fault][:2]))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", *BUILDS[build], *MODES[mode], "-DCCCL_DISABLE_FP16_SUPPORT", f"-I{emu}", f"-I{emu / 'include'}", "-isystem", lib,
                    HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    got = {tuple(l.split()[:3]): l.split()[3] for l in subprocess.run([out / "check"], stdout=subprocess.PIPE, text=True, check=True, timeout=60).stdout.splitlines()}
    if list(got) != list(want) or any(len(got[k]) != len(want[k]) for k in want): return f"{build} {mode}: the lines are not those of answers.txt", 1
    good = got == due
    refused, asked = sum(a != b for k in want for a, b in zip(got[k], want[k])), sum(map(len, want.values()))
    return f"{build} {mode}, {fault or 'the headers'}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}", not good or bool(refused) != bool(fault)


def main():
    lib, rows, numbers = pathlib.Path(sys.argv[1]).resolve(), table(), operands()
    by = lambda flush: {(x, y, q): classes(q, numbers["double"]) if y == "-" else answers(x, y, q, flush, numbers) for x, y, q in rows["keep"]}
    off = sum(a != b for mode, flush in (("keep", NONE), ("ftz", FLOAT)) for k, v in by(flush).items() for a, b in zip(v, rows[mode][k]))
    print(f"{off} answers of the GB10 are not as the definition has it")
    jobs = [(b, m, None, rows[m]) for b in BUILDS for m in MODES] + [("Release", "ftz", fault, by(change)) for fault, (_, _, change) in FAULTS.items()]
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        emu = HERE.parents[1] / "emu"
        if len(sys.argv) > 2:
            first, moved = pathlib.Path(work, "first"), pathlib.Path(work, "moved package")
            subprocess.run(["cmake", "--install", sys.argv[2], "--config", sys.argv[3], "--prefix", first], check=True, stdout=subprocess.DEVNULL)
            first.rename(moved)
            [header] = moved.rglob("device_math.h")
            emu = header.parent
        done = list(pool.map(replay, [(b, m, fault, emu, lib, work, rows[m], due) for b, m, fault, due in jobs]))
    print(*(line for line, _ in done), sep="\n")
    bad = off + sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
