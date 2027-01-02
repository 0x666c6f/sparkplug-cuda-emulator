# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 gate 2318 for cluster_dsmem_split_warps_12block and check its control in a relocated install."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPECTED_SUMMARY = 'cluster_dsmem_split_warps_12block: 4 warps per block stored 3072 words into other blocks before a split arrival, 96 local sums, 2 clusters of 12'


def detect_build_type(build_dir: Path, explicit: str) -> str:
    if explicit:
        return explicit
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text().splitlines():
            if line.startswith("CMAKE_BUILD_TYPE:"):
                val = line.split("=", 1)[1].strip()
                if val:
                    return val
    return "Release"


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: installed.py BUILD_DIR [BUILD_TYPE]")
    build_dir = Path(sys.argv[1]).resolve()
    build_type = detect_build_type(build_dir, sys.argv[2] if len(sys.argv) == 3 else "")
    with tempfile.TemporaryDirectory(prefix="cluster-dsmem-split-warps-12block-installed-") as tmp:
        work = Path(tmp)
        stage_prefix = work / "stage-prefix"
        relocated_prefix = work / "relocated-package"
        src = work / "consumer"
        bld = work / "consumer-build"
        run_dir = work / "relocated-run"
        src.mkdir()
        run_dir.mkdir()

        # 1. Install and relocate the package prefix so no staging paths remain.
        install_cmd = ["cmake", "--install", str(build_dir), "--prefix", str(stage_prefix)]
        if build_type:
            install_cmd += ["--config", build_type]
        subprocess.run(install_cmd, check=True, capture_output=True, text=True)
        shutil.move(str(stage_prefix), str(relocated_prefix))
        if stage_prefix.exists():
            sys.exit(f"FAIL staging prefix still exists after relocation: {stage_prefix}")

        # 2. Independent package validation on the relocated install.
        subprocess.run(
            [sys.executable, str(ROOT / "tools" / "check_core.py"), "--package", str(relocated_prefix)],
            check=True,
        )

        # 3. Build an isolated downstream consumer against the relocated package.
        shutil.copy2(HERE / "check.cpp", src / "check.cpp")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(cluster_dsmem_split_warps_12block_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_dsmem_split_warps_12block_consumer check.cpp)\n"
            "target_link_libraries(cluster_dsmem_split_warps_12block_consumer PRIVATE cuda_emulator::races)\n"
        )
        subprocess.run(
            [
                "cmake",
                "-S",
                str(src),
                "-B",
                str(bld),
                f"-DCMAKE_BUILD_TYPE={build_type}",
                f"-DCMAKE_PREFIX_PATH={relocated_prefix}",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["cmake", "--build", str(bld), "--parallel", "2"],
            check=True,
            capture_output=True,
            text=True,
        )

        # 4. Relocate the consumer binary and remove source/build trees before running.
        relocated_bin = run_dir / "cluster_dsmem_split_warps_12block_consumer"
        shutil.move(str(bld / "cluster_dsmem_split_warps_12block_consumer"), str(relocated_bin))
        shutil.rmtree(bld)
        shutil.rmtree(src)

        golden = (HERE / "gb10-2318.txt").read_text().splitlines()
        if len(golden) != 24:
            sys.exit("FAIL expected 24 GB10 block records")
        done = subprocess.run([str(relocated_bin), "--capture"], capture_output=True, text=True, timeout=90)
        if done.returncode != 0 or done.stderr or done.stdout.splitlines() != golden + [EXPECTED_SUMMARY]:
            sys.exit(f"FAIL capture differs from GB10 gate 2318 (rc={done.returncode})\nstdout: {done.stdout}\nstderr: {done.stderr}")
        # The control: arriving relaxed without a fence orders nothing, so the race check has to stop the launch.
        bare = subprocess.run([str(relocated_bin), "--relaxed"], capture_output=True, text=True, timeout=90)
        if bare.returncode == 0 or "a data race in shared memory" not in bare.stderr:
            sys.exit(f"FAIL --relaxed control was not stopped as a race (rc={bare.returncode})\n{bare.stderr}")

        print(f"relocated installed consumer ({build_type}) PASS: {EXPECTED_SUMMARY}; gate 2318 matched 24 block records; "
              "the --relaxed control was stopped as a race")


if __name__ == "__main__":
    main()
