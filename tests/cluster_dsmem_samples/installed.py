# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 gate 2327 for one cluster_dsmem_sample case and check its control in a relocated install.

    python3 -IB installed.py BUILD_DIR BUILD_TYPE CASE

The consumer is built from the case's unchanged source and launch.h against the relocated package. Its --capture
output has to equal gb10-2327-CASE.txt line for line, with nothing on stderr. The control has to fail: a value
control with exit 1 and its FAIL line, a race control with a nonzero exit and the race check's report."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GATE = 2327
# case: (control flag, whether the emulator's race check stops it, the FAIL line of a value control)
CASES = {
    "histogram": ("--shifted", False, "FAIL: 1581 of 1664 bins differ from the intended histogram"),
    "reduce": ("--shifted", False, "FAIL: 20 of 232 words differ from the intended reduction"),
    "pipeline": ("--unsynced", True, None),
    "scan": ("--inclusive", False, "FAIL: 6708 of 6708 words differ from the intended scan"),
    "allgather": ("--rotated", False, "FAIL: 28672 of 28672 words differ from the intended all-gather"),
}


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def main():
    if len(sys.argv) != 4 or sys.argv[3] not in CASES:
        sys.exit("usage: installed.py BUILD_DIR BUILD_TYPE CASE (" + ", ".join(CASES) + ")")
    build_dir = Path(sys.argv[1]).resolve()
    build_type = sys.argv[2] or "Release"
    case = sys.argv[3]
    flag, race, fail_line = CASES[case]
    golden = (HERE / f"gb10-{GATE}-{case}.txt").read_text().splitlines()
    if len(golden) < 2 or not golden[-1].startswith(f"cluster_dsmem_sample_{case}: "):
        sys.exit(f"FAIL gb10-{GATE}-{case}.txt has no records and summary")
    target = f"cluster_dsmem_sample_{case}_consumer"
    with tempfile.TemporaryDirectory(prefix=f"cluster-dsmem-sample-{case}-installed-") as tmp:
        work = Path(tmp)
        stage, prefix = work / "stage-prefix", work / "relocated-package"
        src, bld, run_dir = work / "consumer", work / "consumer-build", work / "relocated-run"
        src.mkdir()
        run_dir.mkdir()

        # 1. Install, then relocate the prefix so no staging path remains.
        run(["cmake", "--install", str(build_dir), "--prefix", str(stage), "--config", build_type])
        shutil.move(str(stage), str(prefix))
        if stage.exists():
            sys.exit(f"FAIL staging prefix still exists after relocation: {stage}")
        # 2. Validate the relocated package on its own.
        subprocess.run([sys.executable, str(ROOT / "tools" / "check_core.py"), "--package", str(prefix)], check=True)
        # 3. Build a downstream consumer from the unchanged sources.
        shutil.copy2(HERE / f"{case}.cpp", src / f"{case}.cpp")
        shutil.copy2(HERE / "launch.h", src / "launch.h")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            f"project({target} LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            f"add_executable({target} {case}.cpp)\n"
            f"target_link_libraries({target} PRIVATE cuda_emulator::races)\n"
        )
        run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}", f"-DCMAKE_PREFIX_PATH={prefix}"])
        run(["cmake", "--build", str(bld), "--parallel", "2"])
        # 4. Move the binary out and remove the source and build trees before running it.
        binary = run_dir / target
        shutil.move(str(bld / target), str(binary))
        shutil.rmtree(bld)
        shutil.rmtree(src)

        done = subprocess.run([str(binary), "--capture"], capture_output=True, text=True, timeout=90)
        if done.returncode != 0 or done.stderr or done.stdout.splitlines() != golden:
            sys.exit(f"FAIL capture differs from GB10 gate {GATE} (rc={done.returncode})\nstdout: {done.stdout}\nstderr: {done.stderr}")
        control = subprocess.run([str(binary), flag], capture_output=True, text=True, timeout=90)
        if race:
            if control.returncode == 0 or "a data race in shared memory" not in control.stderr:
                sys.exit(f"FAIL {flag} control was not stopped as a race (rc={control.returncode})\n{control.stderr}")
        elif control.returncode != 1 or control.stdout or control.stderr != fail_line + "\n":
            sys.exit(f"FAIL {flag} control (rc={control.returncode})\nstdout: {control.stdout}\nstderr: {control.stderr}")
        print(f"relocated installed consumer ({build_type}) PASS: {golden[-1]}; gate {GATE} matched {len(golden) - 1} records; "
              f"the {flag} control was {'stopped as a race' if race else 'detected'}")


if __name__ == "__main__":
    main()
