"""Replay a GB10's FP32 fma with and without -ftz=true through inline fma.rn.f32 and fma.rn.ftz.f32 on a relocated installed package.

The words are the GB10 answers kept in tests/fma_edges/sets.txt and tests/fma_cancel/sets.txt (fmaf, which nvcc 13.0 and 13.5 turn into
fma.rn.f32 and, with -ftz=true, fma.rn.ftz.f32). The control rounds and flushes the product first (mul.rn.ftz.f32 then add.rn.ftz.f32)
and has to differ from the fused answer on exactly the sets counted here."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

TABLES = {
    "fma_edges": "3bbd51dc523568a89eae1ac3cbfb432623a525b2abf0a5af65ae22ebd501a8de",
    "fma_cancel": "737df9f656558987a0b32a49541942c5772247357285b56812a304d85ce6b121",
}
UNFUSED_DIFFERENCES = 107  # 114 if a lone mul.ftz rounded before it flushed; see README
NEGATIVE_ZERO = 52


def main():
    build, config, compiler, libdir = sys.argv[1:]
    fixture = Path(__file__).resolve().parent
    tests = fixture.parent
    translator = fixture.parents[1] / "tools/inline_ptx.py"
    rows = []
    for name, digest in TABLES.items():
        data = (tests / name / "sets.txt").read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"{name}/sets.txt differs from the GB10 table this replay was written for")
        rows += [(name, line.split()) for line in data.decode().splitlines()]

    with tempfile.TemporaryDirectory(prefix="ptx-fma-ftz-") as directory:
        work = Path(directory)
        staged = work / "staged"
        subprocess.run(["cmake", "--install", build, "--config", config, "--prefix", staged],
                       check=True, stdout=subprocess.DEVNULL)
        package = staged.rename(work / "relocated package")
        include = package / "include/cuda-emulator"
        flags = [compiler, "-std=c++17", "-DCUDA_EMU_CORE_TYPES_ONLY", "-pthread",
                 "-ffp-contract=off", "-O0" if config == "Debug" else "-O3"]
        subprocess.run(flags + ["-DCUDA_EMULATOR_TRANSLATE_PTX", "-I", include, "-I", include / "include",
                                "-E", "-P", fixture / "replay.cpp", "-o", "raw.ii"], cwd=work, check=True)
        subprocess.run([sys.executable, "-IB", translator, "raw.ii", "--strict",
                        "--report", "lowering.json", "-o", "replay.ii"], cwd=work, check=True)
        lowering = json.loads((work / "lowering.json").read_text())
        want = {"fma.rn.f32": 1, "fma.rn.ftz.f32": 1, "mul.rn.ftz.f32": 1, "add.rn.ftz.f32": 1}
        if lowering != {"lowered": want, "refused": {}}:
            raise SystemExit(f"Unexpected PTX lowering: {lowering}")
        subprocess.run(flags + ["replay.ii", package / libdir / "libcuda_emulator_sim.a", "-o", "replay"],
                       cwd=work, check=True)
        inputs = work / "inputs.txt"
        inputs.write_text("".join(" ".join(r[1:4]) + "\n" for _, r in rows))
        output = subprocess.check_output([work / "replay", inputs], text=True, timeout=60).splitlines()

    if len(output) != len(rows):
        raise SystemExit("the replay gave another number of answers")
    wrong, unfused, negative_zero, off = [], 0, 0, {"fma.rn.f32": 0, "fma.rn.ftz.f32": 0}
    for (name, r), line in zip(rows, output):
        plain, ftz, split = (int(v, 16) for v in line.split())
        keep_gb10, ftz_gb10 = int(r[4], 16), int(r[5], 16)
        off["fma.rn.f32"] += plain != keep_gb10
        off["fma.rn.ftz.f32"] += ftz != ftz_gb10
        if plain != keep_gb10 or ftz != ftz_gb10:
            wrong.append(f"{name} set {r[0]}: {r[1]} {r[2]} {r[3]} gave {plain:08x} {ftz:08x}, GB10 {r[4]} {r[5]}")
        unfused += split != ftz_gb10
        negative_zero += ftz_gb10 == 0x80000000
    if wrong:
        raise SystemExit(f"words that differ from the GB10: {off}\n" + "\n".join(wrong[:20]))
    print(f"{len(rows)} sets: fma.rn.f32 and fma.rn.ftz.f32 give all {2 * len(rows)} GB10 words "
          f"({negative_zero} of them -0 with -ftz=true); the product rounded first differs on {unfused}")
    if (unfused, negative_zero) != (UNFUSED_DIFFERENCES, NEGATIVE_ZERO):
        raise SystemExit(f"control counts {unfused}, {negative_zero}, expected {UNFUSED_DIFFERENCES}, {NEGATIVE_ZERO}")


if __name__ == "__main__":
    main()
