# SPDX-License-Identifier: Apache-2.0
"""queries.c, a C11 caller of cudaOccupancyMaxPotentialClusterSize and cudaOccupancyMaxActiveClusters, against a
relocated install, with the kernels of kernels.cu. Its lines have to equal those of GB10 gate 2367 of
tests/cluster_occupancy_runtime that it asks again (opt-in, the 320 sweep records, the geometry cases and the fixed
kernels, in order), and gb10.txt, the GB10 run of these two sources. Two controls: the comparison has to find one
changed active count, and the same C source without the two C declarations has to fail to compile.

    python3 -IB installed.py BUILD_DIR CONFIG"""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def wanted():
    """The lines of gate 2367 that queries.c asks again, in its order: the opt-in, the sweep, then the geometry cases
    and the fixed kernels, which follow each other in the first run."""
    golden = (HERE.parent / "cluster_occupancy_runtime" / "gb10-2367.txt").read_text().splitlines()
    run = golden[:golden.index("RUN [--counted] EXIT 0")]
    keep = [line for line in run if line.startswith(("opt-in ", "OCC "))]
    start = next(i for i, line in enumerate(run) if line.startswith("EDGE plain grid-3-cluster-2 "))
    end = next(i for i, line in enumerate(run) if line.startswith("EDGE fixed8 grid=4,2,3 width=0 "))
    return keep + run[start:end + 1]


def build(prefix, work, build_type, declarations):
    src, bld = work / f"consumer-{declarations}", work / f"consumer-{declarations}-build"
    src.mkdir()
    shutil.copy2(HERE / "kernels.cu", src / "kernels.cpp")
    text = (HERE / "queries.c").read_text()
    if declarations == "without":
        text = "#define cudaOccupancyMaxPotentialClusterSize undeclared_cluster_size\n" \
               "#define cudaOccupancyMaxActiveClusters undeclared_active_clusters\n" + text
    (src / "queries.c").write_text(text)
    (src / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        "project(cluster_occupancy_c_api_consumer LANGUAGES C CXX)\n"
        "find_package(cuda_emulator 0.2 REQUIRED)\n"
        "set(CMAKE_C_STANDARD 11)\nset(CMAKE_C_STANDARD_REQUIRED ON)\nset(CMAKE_C_EXTENSIONS OFF)\n"
        "string(APPEND CMAKE_C_FLAGS \" -Werror=implicit-function-declaration\")\n"
        "add_executable(cluster_occupancy_c_api_consumer queries.c kernels.cpp)\n"
        "target_link_libraries(cluster_occupancy_c_api_consumer PRIVATE cuda_emulator::cuda_emulator)\n")
    subprocess.run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}",
                    f"-DCMAKE_PREFIX_PATH={prefix}"], check=True, capture_output=True, text=True)
    return subprocess.run(["cmake", "--build", str(bld), "--parallel", "2"], capture_output=True, text=True), bld


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: installed.py BUILD_DIR CONFIG")
    build_dir, build_type = Path(sys.argv[1]).resolve(), sys.argv[2] or "Release"
    want = wanted()
    if len(want) != 1 + 320 + 52 + 7:
        sys.exit(f"FAIL gate 2367 gave {len(want)} lines to ask again, not 380")
    capture = (HERE / "gb10.txt").read_text().splitlines()
    with tempfile.TemporaryDirectory(prefix="cluster-occupancy-c-api-installed-") as tmp:
        work = Path(tmp)
        stage, prefix = work / "stage-prefix", work / "relocated-package"
        subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(stage), "--config", build_type],
                       check=True, capture_output=True, text=True)
        shutil.move(str(stage), str(prefix))
        if stage.exists():
            sys.exit(f"FAIL staging prefix still exists after relocation: {stage}")
        done, bld = build(prefix, work, build_type, "with")
        if done.returncode:
            sys.exit(f"FAIL queries.c did not build against the install\n{done.stdout[-3000:]}{done.stderr[-3000:]}")
        run = subprocess.run([str(bld / "cluster_occupancy_c_api_consumer")], capture_output=True, text=True, timeout=120)
        if run.returncode or run.stderr:
            sys.exit(f"FAIL queries.c exited {run.returncode}\n{run.stderr}")
        got = run.stdout.splitlines()
        refused, _ = build(prefix, work, build_type, "without")
        if refused.returncode == 0 or "undeclared_cluster_size" not in refused.stdout + refused.stderr:
            sys.exit("FAIL queries.c built without the two C declarations: the control does not test them")
    for label, expect in (("GB10 gate 2367 of cluster_occupancy_runtime", want), ("gb10.txt", capture)):
        bad = [i for i in range(max(len(got), len(expect))) if i >= len(got) or i >= len(expect) or got[i] != expect[i]]
        if bad:
            i = bad[0]
            sys.exit(f"FAIL {len(bad)} lines differ from {label}\nline {i + 1}: got "
                     f"{got[i] if i < len(got) else '<none>'!r}\n  want {expect[i] if i < len(expect) else '<none>'!r}")
    at = next(i for i, line in enumerate(want) if line.startswith("OCC plain t=32 smem=0 "))
    fields = want[at].split()
    potential, active = fields[4].split("/")
    fields[4] = f"{potential}/{int(active) + 4}"
    wrong = want[:at] + [" ".join(fields)] + want[at + 1:]
    if [i for i in range(len(got)) if got[i] != wrong[i]] != [at]:
        sys.exit("FAIL the comparison did not find the changed active count")
    print(f"relocated installed C consumer ({build_type}) PASS: {len(got)} lines equal GB10 gate 2367 and gb10.txt; "
          "a changed active count was found; without the C declarations queries.c does not compile")


if __name__ == "__main__":
    main()
