# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 gate 2485 of the preferred cluster dimension through the Driver API.

    python3 -IB replay.py BINARY                       the built probe
    python3 -IB replay.py --installed BUILD_DIR CONFIG  probe.cpp built against a relocated install

The probe's output has to equal gb10-2485.txt line for line (two identical GB10 runs), with nothing on stderr, and
the comparison has to find a launch status changed from 912 to 0."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def check(binary, label):
    golden = (HERE / "gb10-2485.txt").read_text().splitlines()
    if len(golden) != 21 or sum(" launch=912," in line for line in golden) != 7:
        sys.exit("FAIL gb10-2485.txt is not the 21 lines of gate 2485 with 7 refused launches")
    done = subprocess.run([str(binary)], capture_output=True, text=True, timeout=120)
    got = done.stdout.splitlines()
    if done.returncode or done.stderr or got != golden:
        bad = [i for i in range(max(len(got), len(golden))) if i >= len(got) or i >= len(golden) or got[i] != golden[i]]
        shown = "\n".join(f"  got  {got[i] if i < len(got) else '<none>'}\n  want {golden[i] if i < len(golden) else '<none>'}" for i in bad[:5])
        sys.exit(f"FAIL {len(bad)} lines differ from GB10 gate 2485 (rc={done.returncode})\n{shown}\n{done.stderr}")
    at = next(i for i, line in enumerate(golden) if line.startswith("CASE preferred-4-alone "))
    wrong = list(golden)
    wrong[at] = wrong[at].replace(" launch=912,", " launch=0,")
    if wrong == got:
        sys.exit("FAIL the comparison did not find a changed launch status")
    print(f"{label} PASS: {len(golden)} lines of GB10 gate 2485 (20 cases, 7 refused with 912); a changed status was found")


def installed(build_dir, build_type):
    with tempfile.TemporaryDirectory(prefix="cluster-driver-preferred-dim-installed-") as tmp:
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
        shutil.copy2(HERE / "probe.cpp", src / "probe.cpp")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(cluster_driver_preferred_dim_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_driver_preferred_dim_consumer probe.cpp)\n"
            "target_link_libraries(cluster_driver_preferred_dim_consumer PRIVATE cuda_emulator::cuda_emulator)\n")
        subprocess.run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}",
                        f"-DCMAKE_PREFIX_PATH={prefix}"], check=True, capture_output=True, text=True)
        subprocess.run(["cmake", "--build", str(bld), "--parallel", "2"], check=True, capture_output=True, text=True)
        binary = run_dir / "cluster_driver_preferred_dim_consumer"
        shutil.move(str(bld / "cluster_driver_preferred_dim_consumer"), str(binary))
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
