# SPDX-License-Identifier: Apache-2.0
"""Every 16-bit input of the short and unsigned short conversions to __half and __nv_bfloat16 and of the one-operand x2 functions, against
GB10. README.md says what is held.

    python3 -IB tests/fp16_bf16_short_x2_allinputs/check.py ctest CXX                  all 65,536 inputs of the 56 results, and three controls
    python3 -IB tests/fp16_bf16_short_x2_allinputs/check.py installed CXX BUILD CONFIG the same, with the headers of the package of BUILD,
                                                                                      installed and then moved

allinputs.cu is unchanged CUDA source, built here as C++ with the emulator's headers. The 16 conversions are held to the GB10 column digests of
tests/ptx_int16_to_short/gb10.json (the cvt forms the CUDA headers compile them to); the 40 x2 results to gb10.txt. Controls, each refused by
exactly the results it changes: one bit in every result (FAULT_FLIP), _rd and _ru exchanged (FAULT_DIRECTION), and the operand's lanes
exchanged (FAULT_LANES)."""
import hashlib, json, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
ROWS = 65536
MODES = ("rn", "rz", "rd", "ru")
PTX = {"rn": "rn", "rz": "rz", "rd": "rm", "ru": "rp"}
SHORT = tuple(f"{s}2{t}_{m}" for t in ("half", "bfloat16") for s in ("short", "ushort") for m in MODES)  # the order of allinputs.cu
FORM = {f"{s}2{t}_{m}": f"cvt.{PTX[m]}.{'f16' if t == 'half' else 'bf16'}.{'s16' if s == 'short' else 'u16'}"
        for t in ("half", "bfloat16") for s in ("short", "ushort") for m in MODES}
FUNCTIONS = ("h2trunc", "h2ceil", "h2floor", "h2rint", "h2sqrt", "h2rsqrt", "h2rcp", "h2log", "h2log2", "h2log10", "h2exp", "h2exp2", "h2exp10",
             "h2sin", "h2cos", "h2tanh", "h2tanh_approx", "__habs2", "__hneg2", "__hisnan2")
PAIR = tuple(f"{t}:{f}" for t in ("half2", "bfloat162") for f in FUNCTIONS)
RESULTS = SHORT + PAIR
CONTROLS = (("FAULT_FLIP", RESULTS), ("FAULT_DIRECTION", tuple(n for n in SHORT if n.endswith(("_rd", "_ru")))), ("FAULT_LANES", PAIR))


def golden():
    columns = json.loads((HERE.parent / "ptx_int16_to_short" / "gb10.json").read_text())["normal"]["columns"]
    gold = {name: columns[FORM[name]] for name in SHORT}
    for line in (HERE / "gb10.txt").read_text().splitlines():
        if line and line[0] != "#":
            name, digest = line.split()
            gold[name] = digest
    assert set(gold) == set(RESULTS), sorted(set(RESULTS) - set(gold))
    return gold


def build(cxx, emu, work, name):
    exe = pathlib.Path(work, name)
    # The program itself at -O2, the controls at -O0 (a quarter of the build time; -O0 and -O2 give the same bytes here).
    subprocess.run([cxx, "-std=c++17", "-O2" if name == "allinputs" else "-O0", "-Wall", "-Wextra", "-Werror", *([f"-D{name}"] if name != "allinputs" else []), f"-I{emu}",
                    f"-I{emu / 'include'}", "-x", "c++", HERE / "allinputs.cu", "-x", "none", "-o", exe], check=True, timeout=600)
    return exe


def digests(exe):
    out = exe.with_suffix(".out")
    subprocess.run([exe, out], check=True, timeout=600)
    data = out.read_bytes()
    assert len(data) == ROWS * (2 * len(SHORT) + 4 * len(PAIR)), len(data)
    wide = 2 * ROWS * len(SHORT)
    got = {n: hashlib.sha256(data[i * 2 * ROWS:(i + 1) * 2 * ROWS]).hexdigest() for i, n in enumerate(SHORT)}
    got.update({n: hashlib.sha256(data[wide + i * 4 * ROWS:wide + (i + 1) * 4 * ROWS]).hexdigest() for i, n in enumerate(PAIR)})
    return got


def main():
    mode, cxx = sys.argv[1], sys.argv[2]
    if (mode, len(sys.argv)) not in (("ctest", 3), ("installed", 5)):
        raise SystemExit(__doc__)
    gold = golden()
    with tempfile.TemporaryDirectory(prefix="short-x2-allinputs-") as work:
        emu = HERE.parents[1] / "emu"
        if mode == "installed":
            first, moved = pathlib.Path(work, "first"), pathlib.Path(work, "moved package")
            subprocess.run(["cmake", "--install", sys.argv[3], "--config", sys.argv[4], "--prefix", first], check=True, stdout=subprocess.DEVNULL)
            first.rename(moved)
            [header] = [h for h in moved.rglob("fp16_family.h")]
            emu = header.parent
            if moved.resolve() not in emu.resolve().parents:
                raise SystemExit("fp16_family.h resolved outside the moved package")
        names = ["allinputs", *(d for d, _ in CONTROLS)]
        with ThreadPoolExecutor(4) as pool:
            built = dict(zip(names, pool.map(lambda n: build(cxx, emu, work, n), names)))
        miss = [n for n, d in digests(built["allinputs"]).items() if d != gold[n]]
        bad = bool(miss)
        print(f"all 65,536 inputs: {len(RESULTS) - len(miss)} of {len(RESULTS)} results equal GB10" + (f", NOT {miss}" if miss else ""))
        for define, due in CONTROLS:
            got = [n for n, d in digests(built[define]).items() if d != gold[n]]
            ok = got == list(due)
            bad |= not ok
            print(f"{define}: " + (f"refused in the {len(got)} results it changes" if ok else f"NOT as due: {got}"))
        return bad


if __name__ == "__main__":
    sys.exit(main())
