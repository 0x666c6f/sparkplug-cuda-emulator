"""Replay GB10 div.rn.f32 and div.rn.ftz.f32 with subnormal and zero operands and underflowing results on a relocated package."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

TABLE = "b74906ef0e563e31e8496232e517df17c908c4fe52971e5c3f6f0d7c2b97684e"
# Rows changed by each control, against the GB10 div.rn.ftz.f32 word; frozen below after an independent check.
CONTROLS = [6, 4, 2, 4]


def main():
    build, config, compiler, libdir = sys.argv[1:]
    fixture = Path(__file__).resolve().parent
    translator = fixture.parents[1] / "tools/inline_ptx.py"
    table = (fixture / "inputs.tsv").read_bytes()
    if hashlib.sha256(table).hexdigest() != TABLE:
        raise SystemExit("GB10 table checksum mismatch")
    rows = [line.split() for line in table.decode().splitlines()]

    with tempfile.TemporaryDirectory(prefix="f32-div-ftz-") as directory:
        work = Path(directory)
        staged = work / "staged"
        subprocess.run(["cmake", "--install", build, "--config", config,
                        "--prefix", staged], check=True, stdout=subprocess.DEVNULL)
        package = staged.rename(work / "relocated package")
        include = package / "include/cuda-emulator"
        flags = [compiler, "-std=c++17", "-DCUDA_EMU_CORE_TYPES_ONLY", "-pthread",
                 "-ffp-contract=off", "-O0" if config == "Debug" else "-O3"]
        subprocess.run(flags + ["-DCUDA_EMULATOR_TRANSLATE_PTX", "-I", include,
                                "-I", include / "include", "-E", "-P",
                                fixture / "replay.cpp", "-o", "raw.ii"], cwd=work, check=True)
        subprocess.run([sys.executable, "-IB", translator, "raw.ii", "--strict",
                        "--report", "lowering.json", "-o", "replay.ii"], cwd=work, check=True)
        lowering = json.loads((work / "lowering.json").read_text())
        if lowering != {"lowered": {"div.rn.f32": 1, "div.rn.ftz.f32": 1}, "refused": {}}:
            raise SystemExit(f"Unexpected PTX lowering: {lowering}")
        subprocess.run(flags + ["replay.ii", package / libdir / "libcuda_emulator_sim.a",
                                "-o", "replay"], cwd=work, check=True)
        inputs = work / "inputs.txt"
        inputs.write_text("".join(f"{r[1]} {r[2]}\n" for r in rows))
        output = [line.split() for line in
                  subprocess.check_output([work / "replay", inputs], text=True, timeout=30).splitlines()]

    if len(output) != len(rows):
        raise SystemExit("the replay gave another number of rows")
    wrong = []
    for r, o in zip(rows, output):
        # div.rn.ftz.f32 is a GB10 word in every row; div.rn.f32 is a GB10 word in the panel rows and
        # the exact quotient rounded to nearest-even in the two sweep rows, which recorded FTZ alone.
        if o[:2] != r[1:3] or o[2] != r[3] or o[3] != r[4]:
            wrong.append(f"{r[0]} {r[1]} / {r[2]}: gave {o[2]} {o[3]}, expected {r[3]} {r[4]}")
    if wrong:
        raise SystemExit("words that differ:\n" + "\n".join(wrong))
    counts = [sum(o[k] != o[3] for o in output) for k in (4, 5, 6, 7)]
    print(f"{len(rows)} rows: div.rn.f32 and div.rn.ftz.f32 match; controls change operand flush {counts[0]}, "
          f"result flush {counts[1]}, flush after rounding {counts[2]}, zero sign {counts[3]}")
    if counts != CONTROLS:
        raise SystemExit(f"control counts {counts}, expected {CONTROLS}")


if __name__ == "__main__":
    main()
