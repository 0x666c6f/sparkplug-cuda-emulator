# SPDX-License-Identifier: Apache-2.0
"""__hdiv and __h2div of __half and __nv_bfloat16 over all ordered pairs, against GB10. README.md says what is held.

    python3 -IB tests/fp16_bf16_div_allpairs/check.py ctest CXX                  CTest: 210 rows, and the two controls
    python3 -IB tests/fp16_bf16_div_allpairs/check.py installed CXX BUILD CONFIG  the control rows and the two controls, with the headers of the
                                                                                package of BUILD, installed and then moved
    python3 -IB tests/fp16_bf16_div_allpairs/check.py subset CXX                 opt-in: 4,333 rows
    python3 -IB tests/fp16_bf16_div_allpairs/check.py full CXX                   opt-in: every row of all 6 results (about 10 minutes)

allpairs.cu is unchanged CUDA source, built here as C++ with the emulator's headers; for each listed first word a and each of the 6 results it
writes the SHA-256 of the 65,536 results of a / b, b = 0 .. 65535. gb10.txt holds, for each result, the SHA-256 of the concatenated row digests
of each row set (GB10, gpuq gate job 2810, twice the same bytes). Row sets: ctest (for each type ±0, ±infinity, the smallest and largest
subnormal and 32 between, 4 NaN payloads: quiet and signalling of both signs, 0x3C00, the largest finite, 64 seeded rows); subset (every a of
__half or __nv_bfloat16 whose exponent field is all zeros or all ones, 0x3C00, 256 seeded rows); control; all. Controls that must be refused,
on the 4 control rows: one result bit changed in row 0x3C00 of each result (FAULT_FLIP), and the lanes of __h2div exchanged (FAULT_SWAP)."""
import hashlib, pathlib, random, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = ("hdiv_half", "h2div_half_lo", "h2div_half_hi", "hdiv_bf16", "h2div_bf16_lo", "h2div_bf16_hi")
GOLDEN = {}
for line in (HERE / "gb10.txt").read_text().splitlines():
    if line and line[0] != "#":
        kind, name, digest = line.split()
        GOLDEN[kind, name] = digest
CONTROL_ROWS = (0x0000, 0x0001, 0x3C00, 0x7FFF)  # the controls need these rows alone: gb10.txt has their digests as the row set "control"


def subset():
    half = [a for a in range(65536) if (a >> 10) & 31 in (0, 31)]
    bf16 = [a for a in range(65536) if (a >> 7) & 255 in (0, 255)]
    rng = random.Random(20270101)
    return sorted(set(half) | set(bf16) | {0x3C00} | set(rng.sample(range(65536), 256)))


def ctest_rows():
    rows = []
    for kind, (top, inf, qnan, snan, largest) in (("half", (0x3FF, 0x7C00, 0x7E00, 0x7C01, 0x7BFF)), ("bf16", (0x7F, 0x7F80, 0x7FC0, 0x7F81, 0x7F7F))):
        subnormal = [1 + (top - 1) * i // 33 for i in range(34)]  # the smallest, the largest and 32 between
        rng = random.Random(f"div-allpairs-ctest-{kind}")
        rows += [0, 0x8000, inf, inf | 0x8000, *subnormal, qnan, snan, qnan | 0x8000, snan | 0x8000, 0x3C00, largest, *rng.sample(range(65536), 64)]
    return list(dict.fromkeys(rows))


ROWS = {"ctest": ctest_rows, "subset": subset, "all": lambda: range(65536)}


def build(cxx, emu, work, name, *defines):
    exe = pathlib.Path(work, name)
    subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", *defines, f"-I{emu}", f"-I{emu / 'include'}", "-x", "c++",
                    HERE / "allpairs.cu", "-x", "none", "-pthread", "-o", exe], check=True, timeout=600)
    return exe


def digests(exe, rows, work):
    """For each result, the SHA-256 of the row digests of `rows`, in that order."""
    listing, out = pathlib.Path(work, f"{exe.name}.rows"), pathlib.Path(work, f"{exe.name}.out")
    listing.write_text("".join(f"{a}\n" for a in rows))
    subprocess.run([exe, listing, out], check=True, timeout=3000)
    data, step = out.read_bytes(), 32 * len(rows)
    assert len(data) == step * len(RESULTS), len(data)
    return {name: hashlib.sha256(data[i * step:(i + 1) * step]).hexdigest() for i, name in enumerate(RESULTS)}


def compare(got, kind):
    return [name for name in RESULTS if got[name] != GOLDEN[kind, name]]


def main():
    mode, cxx = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
    if (mode, len(sys.argv)) not in (("ctest", 3), ("installed", 5), ("subset", 3), ("full", 3)):
        raise SystemExit(__doc__)
    with tempfile.TemporaryDirectory(prefix="div-allpairs-") as work:
        emu = HERE.parents[1] / "emu"
        if mode == "installed":
            first, moved = pathlib.Path(work, "first"), pathlib.Path(work, "moved package")
            subprocess.run(["cmake", "--install", sys.argv[3], "--config", sys.argv[4], "--prefix", first], check=True, stdout=subprocess.DEVNULL)
            first.rename(moved)
            [header] = [h for h in moved.rglob("fp16_family.h")]
            emu = header.parent
            if moved.resolve() not in emu.resolve().parents:
                raise SystemExit("fp16_family.h resolved outside the moved package")
        exe = build(cxx, emu, work, "allpairs")
        name = "control" if mode == "installed" else mode
        rows = CONTROL_ROWS if mode == "installed" else ROWS[mode]()
        wrong = compare(digests(exe, rows, work), name)
        print(f"{len(rows)} rows of 65,536 pairs: {len(RESULTS) - len(wrong)} of {len(RESULTS)} results equal GB10" + (f", NOT {wrong}" if wrong else ""))
        bad = bool(wrong)
        if mode in ("ctest", "installed"):
            for label, define, refused in (("flip", "-DFAULT_FLIP", list(RESULTS)), ("swap", "-DFAULT_SWAP", [n for n in RESULTS if "h2div" in n])):
                got = compare(digests(build(cxx, emu, work, label, define), CONTROL_ROWS, work), "control")
                ok = got == refused
                bad |= not ok
                print(f"{define[2:]}: {'refused in' if ok else 'NOT refused as due:'} {got}")
        return bad


if __name__ == "__main__":
    sys.exit(main())
