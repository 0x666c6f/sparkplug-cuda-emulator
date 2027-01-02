# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 gate 2367 of the two cluster occupancy queries, in the build tree or from a relocated install.

    python3 -IB replay.py BINARY                       run the built check
    python3 -IB replay.py --installed BUILD_DIR CONFIG  build check.cpp against a relocated install, then run it

The runs of each mode, with their exit statuses and lines, have to equal gb10-2367.txt. The comparison has to find a
deliberately wrong record: one active count of the golden changed by 4. A null configuration, which crashes the
process on a GB10, has to stop the emulator with its diagnostic."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODES = ["", "--counted", "--null-output"]
NULL_CONFIG = "a cluster occupancy query without a configuration, which the GB10 driver dereferences"


def runs(binary):
    lines = []
    for mode in MODES:
        done = subprocess.run([str(binary)] + ([mode] if mode else []), capture_output=True, text=True, timeout=120)
        if done.stderr:
            sys.exit(f"FAIL [{mode}] wrote to stderr: {done.stderr}")
        lines.append(f"RUN [{mode}] EXIT {done.returncode}")
        lines += done.stdout.splitlines()
    return lines


def differences(got, want):
    return [i for i in range(max(len(got), len(want))) if i >= len(got) or i >= len(want) or got[i] != want[i]]


def check(binary, label):
    golden = (HERE / "gb10-2367.txt").read_text().splitlines()
    records = sum(line.startswith("OCC ") for line in golden)
    if records != 320 or len(golden) != 415:
        sys.exit(f"FAIL gb10-2367.txt has {records} sweep records and {len(golden)} lines, not 320 and 415")
    got = runs(binary)
    bad = differences(got, golden)
    if bad:
        shown = "\n".join(f"line {i + 1}: got {got[i] if i < len(got) else '<none>'!r}\n  want {golden[i] if i < len(golden) else '<none>'!r}" for i in bad[:5])
        sys.exit(f"FAIL {len(bad)} lines differ from GB10 gate 2367\n{shown}")
    # The control: one wrong active count has to be found, on its line only.
    at = next(i for i, line in enumerate(golden) if line.startswith("OCC plain t=32 smem=0 "))
    fields = golden[at].split()
    potential, active = fields[4].split("/")
    fields[4] = f"{potential}/{int(active) + 4}"
    wrong = golden[:at] + [" ".join(fields)] + golden[at + 1:]
    if differences(got, wrong) != [at]:
        sys.exit("FAIL the comparison did not find the changed active count")
    refused = subprocess.run([str(binary), "--null-config"], capture_output=True, text=True, timeout=60)
    if refused.returncode == 0 or NULL_CONFIG not in refused.stderr:
        sys.exit(f"FAIL --null-config was not refused (rc={refused.returncode})\n{refused.stderr}")
    print(f"{label} PASS: {len(golden)} lines of GB10 gate 2367 ({records} sweep records of 16 shapes) matched; "
          "a changed active count was found; a null configuration was refused")


def installed(build_dir, build_type):
    with tempfile.TemporaryDirectory(prefix="cluster-occupancy-runtime-installed-") as tmp:
        work = Path(tmp)
        stage, prefix = work / "stage-prefix", work / "relocated-package"
        src, bld, run_dir = work / "consumer", work / "consumer-build", work / "relocated-run"
        src.mkdir()
        run_dir.mkdir()
        subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(stage), "--config", build_type],
                       check=True, capture_output=True, text=True)
        shutil.move(str(stage), str(prefix))
        if stage.exists():
            sys.exit(f"FAIL staging prefix still exists after relocation: {stage}")
        subprocess.run([sys.executable, str(ROOT / "tools" / "check_core.py"), "--package", str(prefix)], check=True)
        shutil.copy2(HERE / "check.cpp", src / "check.cpp")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(cluster_occupancy_runtime_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_occupancy_runtime_consumer check.cpp)\n"
            "target_link_libraries(cluster_occupancy_runtime_consumer PRIVATE cuda_emulator::cuda_emulator)\n")
        subprocess.run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}",
                        f"-DCMAKE_PREFIX_PATH={prefix}"], check=True, capture_output=True, text=True)
        subprocess.run(["cmake", "--build", str(bld), "--parallel", "2"], check=True, capture_output=True, text=True)
        binary = run_dir / "cluster_occupancy_runtime_consumer"
        shutil.move(str(bld / "cluster_occupancy_runtime_consumer"), str(binary))
        shutil.rmtree(bld)
        shutil.rmtree(src)
        check(binary, f"relocated installed consumer ({build_type})")


def main():
    if len(sys.argv) == 2:
        check(Path(sys.argv[1]).resolve(), "in-tree")
    elif len(sys.argv) == 4 and sys.argv[1] == "--installed":
        installed(Path(sys.argv[2]).resolve(), sys.argv[3] or "Release")
    else:
        sys.exit("usage: replay.py BINARY | replay.py --installed BUILD_DIR CONFIG")


if __name__ == "__main__":
    main()
