# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 gate 2453 of cudaLaunchKernel with __cluster_dims__ kernels.

    python3 -IB replay.py BINARY CASE                     one case of the built check
    python3 -IB replay.py --installed BUILD_DIR CONFIG    every case, built against a relocated install

`CASE --capture` has to print gb10-2453-CASE.txt line for line with nothing on stderr. A case that runs also has to
fail its --wrong-peer control as the GB10 did. For every case the comparison has to find a changed launch status."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GATE = 2453
# case: the GB10's --wrong-peer line on stderr, or None where the launch is refused (912)
CASES = {
    "2x1x1": "FAIL: 8 of 8 blocks differ from what the declared cluster gives",
    "2x2x1": "FAIL: 24 of 24 blocks differ from what the declared cluster gives",
    "2x2x2": "FAIL: 32 of 32 blocks differ from what the declared cluster gives",
    "8x1x1": "FAIL: 32 of 32 blocks differ from what the declared cluster gives",
    "3x4x1": "FAIL: 24 of 24 blocks differ from what the declared cluster gives",
    "3x4x1-portable": None,
    "2x1x1-grid-3": None,
    "2x2x1-grid-4x3": None,
}


def check(binary, case):
    golden = (HERE / f"gb10-{GATE}-{case}.txt").read_text().splitlines()
    done = subprocess.run([str(binary), case, "--capture"], capture_output=True, text=True, timeout=120)
    got = done.stdout.splitlines()
    if done.returncode or done.stderr or got != golden:
        sys.exit(f"FAIL {case} differs from GB10 gate {GATE} (rc={done.returncode})\nstdout: {done.stdout}\nstderr: {done.stderr}")
    status = golden[0].replace(" status=912 ", " status=0 ") if " status=912 " in golden[0] else golden[0].replace(" status=0 ", " status=912 ")
    if status == golden[0] or [status] + golden[1:] == got:
        sys.exit(f"FAIL {case}: the comparison did not find a changed launch status")
    want = CASES[case]
    control = subprocess.run([str(binary), case, "--wrong-peer"], capture_output=True, text=True, timeout=120)
    if want is None:
        if control.returncode or control.stdout.splitlines() != golden[:1]:
            sys.exit(f"FAIL {case} --wrong-peer: a refused launch has to stay refused\n{control.stdout}{control.stderr}")
    elif control.returncode != 1 or control.stderr != want + "\n":
        sys.exit(f"FAIL {case} --wrong-peer was not found (rc={control.returncode})\n{control.stderr}")
    return len(golden)


def installed(build_dir, build_type):
    with tempfile.TemporaryDirectory(prefix="cluster-dims-basic-launch-installed-") as tmp:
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
            "project(cluster_dims_basic_launch_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_dims_basic_launch_consumer check.cpp)\n"
            "target_link_libraries(cluster_dims_basic_launch_consumer PRIVATE cuda_emulator::cuda_emulator)\n")
        subprocess.run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}",
                        f"-DCMAKE_PREFIX_PATH={prefix}"], check=True, capture_output=True, text=True)
        subprocess.run(["cmake", "--build", str(bld), "--parallel", "2"], check=True, capture_output=True, text=True)
        binary = run_dir / "cluster_dims_basic_launch_consumer"
        shutil.move(str(bld / "cluster_dims_basic_launch_consumer"), str(binary))
        shutil.rmtree(bld)
        shutil.rmtree(src)
        lines = sum(check(binary, case) for case in CASES)
        print(f"relocated installed consumer ({build_type}) PASS: {len(CASES)} cases, {lines} lines of GB10 gate {GATE}; "
              "every control found")


def main():
    if len(sys.argv) == 3 and sys.argv[2] in CASES:
        lines = check(Path(sys.argv[1]).resolve(), sys.argv[2])
        print(f"{sys.argv[2]} PASS: {lines} lines of GB10 gate {GATE}; the controls were found")
    elif len(sys.argv) == 4 and sys.argv[1] == "--installed":
        installed(Path(sys.argv[2]).resolve(), sys.argv[3] or "Release")
    else:
        sys.exit("usage: replay.py BINARY CASE | replay.py --installed BUILD_DIR CONFIG")


if __name__ == "__main__":
    main()
