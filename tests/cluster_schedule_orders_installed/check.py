# SPDX-License-Identifier: Apache-2.0
"""The first schedule-order batch (tests/cluster_schedule_orders, #1440) from a relocated install.

    python3 -IB check.py BUILD_DIR CONFIG

Installs the build, moves the package, and builds the 12 fixtures of that batch and its control.cpp with the installed
package alone (cuda_emulator::cuda_emulator, or cuda_emulator::races where the tree links it). Each fixture's --capture output then has to have the SHA-256 that the
GB10 printed (../cluster_schedule_orders/gb10.json, gates 2540 and 2543) under all 6 block and warp orders, through
that folder's unchanged orders.py. The control has to give different winners between the orders, and a fixture run
under another fixture's name has to fail the comparison (wrong-digest control)."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BATCH = HERE.parent / "cluster_schedule_orders"
# Source of each fixture; RACES: linked with cuda_emulator::races, as in the tree.
RACES = {"cluster_dsmem_sample_histogram", "cluster_dsmem_sample_reduce", "cluster_dsmem_sample_pipeline",
         "cluster_dsmem_sample_scan", "cluster_dsmem_sample_allgather", "cluster_dsmem_split_warps_12block"}
FIXTURES = {
    "cluster_dsmem_sample_histogram": "cluster_dsmem_samples/histogram.cpp",
    "cluster_dsmem_sample_reduce": "cluster_dsmem_samples/reduce.cpp",
    "cluster_dsmem_sample_pipeline": "cluster_dsmem_samples/pipeline.cpp",
    "cluster_dsmem_sample_scan": "cluster_dsmem_samples/scan.cpp",
    "cluster_dsmem_sample_allgather": "cluster_dsmem_samples/allgather.cpp",
    "cluster_dsmem_shapes_12block": "cluster_dsmem_shapes_12block/check.cpp",
    "cluster_dsmem_widths_12block": "cluster_dsmem_widths_12block/check.cpp",
    "cluster_dsmem_split_warps_12block": "cluster_dsmem_split_warps_12block/check.cpp",
    "cluster_dsmem_rank_matrix_12block": "cluster_dsmem_rank_matrix_12block/check.cpp",
    "cluster_multicast_12block": "cluster_multicast_12block/check.cpp",
    "cluster_dsmem_rank_remap_12block": "cluster_dsmem_rank_remap_12block/check.cpp",
    "cluster_dsmem_rank_remap_atomic_cas": "cluster_dsmem_rank_remap_atomic_cas/check.cpp",
}


def orders(*argv):
    return subprocess.run([sys.executable, "-IB", str(BATCH / "orders.py"), *map(str, argv)], capture_output=True,
                          text=True, timeout=1200)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    build_dir, config = Path(sys.argv[1]).resolve(), sys.argv[2] or "Release"
    with tempfile.TemporaryDirectory(prefix="cluster-schedule-orders-installed-") as tmp:
        work = Path(tmp)
        stage, prefix = work / "stage", work / "relocated package"
        src, bld, run_dir = work / "consumer", work / "consumer-build", work / "run"
        src.mkdir()
        run_dir.mkdir()
        subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(stage), "--config", config],
                       check=True, capture_output=True, text=True)
        shutil.move(str(stage), str(prefix))
        lists = ["cmake_minimum_required(VERSION 3.16)\n", "project(cluster_schedule_orders_installed LANGUAGES CXX)\n",
                 "find_package(cuda_emulator 0.2 REQUIRED)\n"]
        for name, source in [*FIXTURES.items(), ("cluster_schedule_orders_control_kernel", "cluster_schedule_orders/control.cpp")]:
            path = (ROOT / "tests" / source).as_posix()  # built where it is, so that relative includes resolve
            library = "cuda_emulator::races" if name in RACES else "cuda_emulator::cuda_emulator"
            lists.append(f'add_executable({name} "{path}")\ntarget_link_libraries({name} PRIVATE {library})\n')
        (src / "CMakeLists.txt").write_text("".join(lists))
        subprocess.run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={config}",
                        f"-DCMAKE_PREFIX_PATH={prefix}"], check=True, capture_output=True, text=True)
        built = subprocess.run(["cmake", "--build", str(bld), "--parallel", "4"], capture_output=True, text=True)
        if built.returncode:
            sys.exit(f"FAIL the installed consumers did not build\n{built.stdout[-3000:]}{built.stderr[-3000:]}")
        for name in [*FIXTURES, "cluster_schedule_orders_control_kernel"]:
            shutil.move(str(bld / name), str(run_dir / name))
        shutil.rmtree(bld)
        for name in FIXTURES:
            done = orders(run_dir / name, "--capture")
            if done.returncode:
                sys.exit(f"FAIL installed {name}\n{done.stdout[-1500:]}{done.stderr[-1500:]}")
            print(done.stdout.strip())
        done = orders("--control", run_dir / "cluster_schedule_orders_control_kernel")
        if done.returncode:
            sys.exit(f"FAIL installed control\n{done.stdout}{done.stderr}")
        print(done.stdout.strip())
        wrong = work / "wrong"
        wrong.mkdir()
        shutil.copy2(run_dir / "cluster_dsmem_sample_histogram", wrong / "cluster_dsmem_sample_reduce")
        done = orders(wrong / "cluster_dsmem_sample_reduce", "--capture")
        if done.returncode == 0 or "is not what the GB10 printed" not in done.stderr + done.stdout:
            sys.exit("FAIL the histogram's output was taken for the reduce sample's GB10 digest")
        print("wrong-digest control PASS: the histogram under the reduce sample's name was refused")
    print(f"cluster_schedule_orders_installed PASS ({config}): {len(FIXTURES)} relocated fixtures kept the GB10's output "
          "under 6 block and warp orders")


if __name__ == "__main__":
    main()
