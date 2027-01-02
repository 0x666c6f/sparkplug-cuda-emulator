# SPDX-License-Identifier: Apache-2.0
"""cluster_dsmem_5x1x2_zpartner from a relocated install, against GB10 gpuq job 4340.

    python3 -IB installed.py BUILD_DIR [BUILD_TYPE]

It installs the build, moves the package, checks it with tools/check_core.py --package, builds the unchanged
check.cpp against that package alone, moves the binary and removes the trees. Then gb10.py has to pass on the
relocated binary and a relocated copy of gb10.txt (40 right and 40 wrong-peer records under 6 orders), a copy with
one word of one right record changed has to be refused, and gb10.txt and check.cpp keep their pinned SHA-256."""

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PINNED = {"gb10.txt": "b06cf4bfc6689df4a0c7231d2fb0fd524e343d7b87c0d68aa34f2b804ae695a9", "check.cpp": "de23477db02c1b16fcbd9e664c4f59be9419eb7bd81441e60fdeac3b4d228288"}


def build_type_of(build_dir, explicit):
    if explicit:
        return explicit
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text().splitlines():
            if line.startswith("CMAKE_BUILD_TYPE:") and line.split("=", 1)[1].strip():
                return line.split("=", 1)[1].strip()
    return "Release"


def pinned():
    for name, want in PINNED.items():
        got = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        if got != want:
            sys.exit(f"FAIL {name} has SHA-256 {got}, not the pinned {want}")


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    build_dir = Path(sys.argv[1]).resolve()
    build_type = build_type_of(build_dir, sys.argv[2] if len(sys.argv) == 3 else "")
    pinned()
    with tempfile.TemporaryDirectory(prefix="cluster-dsmem-5x1x2-zpartner-installed-") as tmp:
        work = Path(tmp)
        stage, package, src, bld, run_dir = (work / n for n in ("stage", "package", "consumer", "consumer-build", "run"))
        src.mkdir()
        run_dir.mkdir()
        cmd = ["cmake", "--install", str(build_dir), "--prefix", str(stage)] + (["--config", build_type] if build_type else [])
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        shutil.move(str(stage), str(package))
        if stage.exists():
            sys.exit("FAIL the staging prefix still exists after the move")
        subprocess.run([sys.executable, str(ROOT / "tools" / "check_core.py"), "--package", str(package)], check=True)
        shutil.copy2(HERE / "check.cpp", src / "check.cpp")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(cluster_dsmem_5x1x2_zpartner_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_dsmem_5x1x2_zpartner_consumer check.cpp)\n"
            "target_link_libraries(cluster_dsmem_5x1x2_zpartner_consumer PRIVATE cuda_emulator::cuda_emulator)\n")
        subprocess.run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}",
                        f"-DCMAKE_PREFIX_PATH={package}"], check=True, capture_output=True, text=True)
        subprocess.run(["cmake", "--build", str(bld), "--parallel", "2"], check=True, capture_output=True, text=True)
        binary = run_dir / "cluster_dsmem_5x1x2_zpartner_consumer"
        shutil.move(str(bld / binary.name), str(binary))
        shutil.rmtree(bld)
        shutil.rmtree(src)
        golden = run_dir / "gb10.txt"
        shutil.copy2(HERE / "gb10.txt", golden)
        replay = [sys.executable, "-IB", str(HERE / "gb10.py"), str(binary)]
        done = subprocess.run(replay + [str(golden)], capture_output=True, text=True, timeout=240)
        if done.returncode or not done.stdout.startswith("cluster_dsmem_5x1x2_zpartner_gb10 PASS: "):
            sys.exit(f"FAIL the relocated consumer ({build_type}) does not match the GB10\n{done.stdout}{done.stderr}")
        lines = golden.read_text().splitlines(keepends=True)
        at = next(i for i, l in enumerate(lines) if l.startswith("BLOCK zpartner 7 "))
        words = lines[at].split()
        words[3 + 30] = f"{int(words[3 + 30], 16) ^ 1:08x}"  # one guard/payload word of block 7
        tampered = run_dir / "tampered.txt"
        tampered.write_text("".join(lines[:at] + [" ".join(words) + "\n"] + lines[at + 1:]))
        bad = subprocess.run(replay + [str(tampered)], capture_output=True, text=True, timeout=240)
        if bad.returncode == 0 or "the right run is not the GB10's" not in bad.stdout + bad.stderr:
            sys.exit(f"FAIL a GB10 file with one changed word was accepted ({build_type})")
    pinned()
    print(f"relocated installed consumer ({build_type}) PASS: {done.stdout.strip()[len('cluster_dsmem_5x1x2_zpartner_gb10 PASS: '):]}; "
          "a changed GB10 word was refused")


if __name__ == "__main__":
    main()
