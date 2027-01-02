# SPDX-License-Identifier: Apache-2.0
"""The fma family of __half and __nv_bfloat16 on every (a, b) with 16 fixed third operands, against GB10. README.md says what is held.

    python3 -IB tests/fp16_bf16_fma_allpairs/check.py ctest CXX                  CTest: 48 sampled rows per type, and the five controls
    python3 -IB tests/fp16_bf16_fma_allpairs/check.py installed CXX BUILD CONFIG the control rows and the five controls, with the headers of
                                                                               the package of BUILD, installed and then moved
    python3 -IB tests/fp16_bf16_fma_allpairs/check.py full CXX                   opt-in: all 65,536 rows of both types (hours on a CPU)

allpairs.cu is unchanged CUDA source, built here as C++ with the emulator's headers. A row is the first operand a: for each of the 7 results it
writes the SHA-256 of the row's 16 cell digests (one per third operand), each the SHA-256 of the results for all 65,536 b. gb10.txt holds, for
each type and result, the SHA-256 of the GB10 row digests over a row set (the CTest rows, the control rows, all rows). The CTest rows are a
sample; the claim over every row rests on the opt-in full run and on the recorded offline comparison (evidence.json). Controls, each refused by
exactly the results it changes, on the control rows: one bit changed in every result at a = b = C[k] = 1 (FAULT_FLIP), the _sat forms without
their clamp (FAULT_SAT), the _relu forms without ReLU (FAULT_RELU), the lanes of A, B and C exchanged (FAULT_LANES), and each fma as a rounded
product and then a rounded sum (FAULT_SPLIT)."""
import hashlib, pathlib, random, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
TYPES = ("half", "bf16")
RESULTS = ("hfma", "hfma_sat", "hfma_relu", "hfma2", "hfma2_sat", "hfma2_relu", "hcmadd")  # the order of allpairs.cu
C_WORDS = {"half": (0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0xFD55, 0x3C00, 0xBC00, 0x0001, 0x8001, 0x7BFF, 0xFBFF, 0x0400, 0x8400, 0x3BFF, 0x3800),
           "bf16": (0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFF95, 0x3F80, 0xBF80, 0x0001, 0x8001, 0x7F7F, 0xFF7F, 0x0080, 0x8080, 0x3F7F, 0x3F00)}
# 1.0 (where FAULT_FLIP acts), a row of inexact products, -0 and the largest finite value: together they show every control in every result it
# changes (a NaN row would hide some).
CONTROL_ROWS = {"half": (0x3C00, 0x3E01, 0x8000, 0x7BFF), "bf16": (0x3F80, 0x3FC1, 0x8000, 0x7F7F)}
CONTROLS = (("FAULT_FLIP", RESULTS), ("FAULT_SAT", ("hfma_sat", "hfma2_sat")), ("FAULT_RELU", ("hfma_relu", "hfma2_relu")),
            ("FAULT_LANES", ("hfma2", "hfma2_sat", "hfma2_relu", "hcmadd")), ("FAULT_SPLIT", RESULTS))
GOLDEN = {}
for line in (HERE / "gb10.txt").read_text().splitlines():
    if line and line[0] != "#":
        rows, kind, name, digest = line.split()
        GOLDEN[rows, kind, name] = digest


def ctest_rows(kind):
    """The control rows, the 16 third-operand words as first operands, and 28 seeded rows."""
    rows = list(dict.fromkeys([*CONTROL_ROWS[kind], *C_WORDS[kind]]))
    rng = random.Random(f"fma-allpairs-ctest-{kind}")
    while len(rows) < 48:
        a = rng.randrange(65536)
        if a not in rows:
            rows.append(a)
    return rows


ROWS = {"ctest": ctest_rows, "control": lambda kind: list(CONTROL_ROWS[kind]), "all": lambda kind: list(range(65536))}


def build(cxx, emu, work, name):
    exe = pathlib.Path(work, name)
    subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", *([f"-D{name}"] if name != "allpairs" else []), f"-I{emu}",
                    f"-I{emu / 'include'}", "-x", "c++", HERE / "allpairs.cu", "-x", "none", "-pthread", "-o", exe], check=True, timeout=900)
    return exe


def digests(exe, kind, rows, work):
    """For each result, the SHA-256 of the row digests of `rows`, in that order."""
    listing, out = pathlib.Path(work, f"{exe.name}.{kind}.rows"), pathlib.Path(work, f"{exe.name}.{kind}.out")
    listing.write_text("".join(f"{a}\n" for a in rows))
    subprocess.run([exe, kind, listing, out], check=True, timeout=36000)
    data, n = out.read_bytes(), len(rows)
    assert len(data) == 4 * n + 32 * n * len(RESULTS), len(data)
    return {name: hashlib.sha256(data[4 * n + i * 32 * n:4 * n + (i + 1) * 32 * n]).hexdigest() for i, name in enumerate(RESULTS)}


def wrong(got, rows, kind):
    return [name for name in RESULTS if got[name] != GOLDEN[rows, kind, name]]


def main():
    mode, cxx = sys.argv[1], sys.argv[2]
    if (mode, len(sys.argv)) not in (("ctest", 3), ("installed", 5), ("full", 3)):
        raise SystemExit(__doc__)
    with tempfile.TemporaryDirectory(prefix="fma-allpairs-") as work:
        emu = HERE.parents[1] / "emu"
        if mode == "installed":
            first, moved = pathlib.Path(work, "first"), pathlib.Path(work, "moved package")
            subprocess.run(["cmake", "--install", sys.argv[3], "--config", sys.argv[4], "--prefix", first], check=True, stdout=subprocess.DEVNULL)
            first.rename(moved)
            [header] = [h for h in moved.rglob("fp16_family.h")]
            emu = header.parent
            if moved.resolve() not in emu.resolve().parents:
                raise SystemExit("fp16_family.h resolved outside the moved package")
        controls = CONTROLS if mode in ("ctest", "installed") else ()
        names = ["allpairs", *(d for d, _ in controls)]
        with ThreadPoolExecutor(len(names)) as pool:  # the programs build at the same time
            built = dict(zip(names, pool.map(lambda n: build(cxx, emu, work, n), names)))
        bad = False
        rows_name = {"installed": "control", "full": "all"}.get(mode, mode)
        for kind in TYPES:
            rows = ROWS[rows_name](kind)
            miss = wrong(digests(built["allpairs"], kind, rows, work), rows_name, kind)
            bad |= bool(miss)
            print(f"{kind}: {len(rows)} rows x 65,536 b x 16 c: {len(RESULTS) - len(miss)} of {len(RESULTS)} results equal GB10" + (f", NOT {miss}" if miss else ""))
        for define, due in controls:
            for kind in TYPES:
                got = wrong(digests(built[define], kind, CONTROL_ROWS[kind], work), "control", kind)
                ok = got == list(due)
                bad |= not ok
                print(f"{define} {kind}: " + (f"refused in the {len(got)} results it changes" if ok else f"NOT as due: {got}"))
        return bad


if __name__ == "__main__":
    sys.exit(main())
