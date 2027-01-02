"""Replay GB10 addition with subnormal and signed-zero operands and verify the FTZ substitutions that they tell apart."""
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
        "e633b3a56b52088edd5326094d215aa80f86d4d91b5489ecee6e50e42441d93e"
    ):
        raise SystemExit("GB10 table checksum mismatch")

    with tempfile.TemporaryDirectory(prefix="f32-add-ftz-") as directory:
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
        if lowering != {"lowered": {"add.rn.f32": 1, "add.rn.ftz.f32": 1}, "refused": {}}:
            raise SystemExit(f"Unexpected PTX lowering: {lowering}")
        subprocess.run(flags + ["replay.ii", package / libdir / "libcuda_emulator_sim.a",
                                "-o", "replay"], cwd=work, check=True)
        rows = [line.split() for line in reference.splitlines()]
        inputs = work / "inputs.tsv"
        inputs.write_bytes(b"".join(b" ".join(row[:2]) + b"\n" for row in rows))
        actual = subprocess.check_output([work / "replay", inputs], timeout=30)

    if actual != reference:
        raise SystemExit(f"Replay differs from the GB10 words\nExpected:\n{reference.decode()}"
                         f"Actual:\n{actual.decode()}")
    failures = [{i for i, row in enumerate(rows) if row[column] != row[3]}
                for column in (4, 5, 6)]
    if [len(indices) for indices in failures] != [2, 0, 4]:
        raise SystemExit(f"Unexpected fault coverage: {failures}")
    print("14 exact GB10 result words. Fault differences: operand flush 2, "
          "result flush 0 (nothing subnormal is left once the operands are flushed), lost negative zero 4.")


if __name__ == "__main__":
    main()
