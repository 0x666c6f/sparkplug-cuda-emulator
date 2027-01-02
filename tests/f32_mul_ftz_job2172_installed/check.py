"""Replay GB10 multiplication and verify three independent FTZ substitutions."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    build, config, compiler, libdir = sys.argv[1:]
    fixture = Path(__file__).resolve().parent
    translator = fixture.parents[1] / "tools/inline_ptx.py"
    reference = (fixture / "gb10.tsv").read_bytes()
    if hashlib.sha256(reference).hexdigest() != (
        "fb63e08dc6dd0b7798a37b6db2c7b63af735803968faf43d498b58fa4f082cf7"
    ):
        raise SystemExit("Gate 2172 capture checksum mismatch")

    with tempfile.TemporaryDirectory(prefix="f32-mul-ftz-") as directory:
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
        if lowering != {"lowered": {"mul.rn.f32": 1, "mul.rn.ftz.f32": 1}, "refused": {}}:
            raise SystemExit(f"Unexpected PTX lowering: {lowering}")
        subprocess.run(flags + ["replay.ii", package / libdir / "libcuda_emulator_sim.a",
                                "-o", "replay"], cwd=work, check=True)
        rows = [line.split() for line in reference.splitlines()]
        inputs = work / "inputs.tsv"
        inputs.write_bytes(b"".join(b" ".join(row[:2]) + b"\n" for row in rows))
        actual = subprocess.check_output([work / "replay", inputs], timeout=30)

    if actual != reference:
        raise SystemExit(f"Replay differs from gate 2172\nExpected:\n{reference.decode()}"
                         f"Actual:\n{actual.decode()}")
    failures = [{i for i, row in enumerate(rows) if row[column] != row[3]}
                for column in (4, 5, 6)]
    if [len(indices) for indices in failures] != [4, 2, 4] or failures[0] & failures[1]:
        raise SystemExit(f"Unexpected fault coverage: {failures}")
    print("16 exact GB10 result words. Fault differences: operand flush 4, "
          "result flush 2, lost negative zero 4.")


if __name__ == "__main__":
    main()
