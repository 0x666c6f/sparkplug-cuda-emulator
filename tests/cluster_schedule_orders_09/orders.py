# SPDX-License-Identifier: Apache-2.0
"""Run the last cluster fixtures of the rank-1 list under the emulator's block and warp orders.

    python3 -IB orders.py --direct BINARY [ARG...]       a fixture that checks itself against committed GB10 data (or
                                                         an emulator-only refusal): exit 0 and an empty stderr under
                                                         every order, and the same stdout as in the default order
    python3 -IB orders.py --script [ARG...]              an installed-package test: exit 0 under every order
    python3 -IB orders.py --control BINARY               control.cpp: its results have to differ between the orders
    python3 -IB orders.py --installed BUILD_DIR CONFIG   the single-file fixtures and the control, from a relocated install

These fixtures hold their own results to GB10 captures that are already in the tree (DIRECT below names them), so no
digest is kept here: what this adds is that no block or warp order changes what they print or how they end."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# (CUDA_EMU_BLOCK_ORDER, CUDA_EMU_WARP_ORDER); None: the variable is not set
ORDERS = [(None, None), ("ascending", "ascending"), ("descending", "descending"), ("seeded:5", "seeded:7"),
          ("seeded:11", "interleaved:3"), ("descending", "interleaved:1")]
# Single-file fixtures: their source and the committed data files they compare with.
DIRECT = {
    "cluster_geometry_reject": ("cluster_geometry_reject", ["cluster/preferred.json", "cluster_occupancy/gb10.txt"]),
    "cluster_preferred_fallback": ("cluster_preferred_fallback", ["cluster/preferred.json"]),
    "cluster_peer_mapping": ("cluster_peer_mapping", ["cluster/gb10.json", "cluster_peer_mapping/extra_gb10.txt"]),
    "cluster_geometry_fixed": ("cluster_geometry_fixed", ["cluster_geometry_fixed/gb10.txt", "cluster_occupancy/gb10.txt"]),
    "cluster_mode_job170": ("cluster_mode_job170_installed", ["cluster_occupancy/gb10.txt"]),
    "cluster_dsmem_range": ("cluster_dsmem_range", []),
    "cluster_dsmem_bounds": ("cluster_dsmem_bounds", []),
}


def run(argv, blocks, warps, timeout=600):
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_EMU_BLOCK_ORDER", "CUDA_EMU_WARP_ORDER")}
    if blocks:
        env["CUDA_EMU_BLOCK_ORDER"] = blocks
    if warps:
        env["CUDA_EMU_WARP_ORDER"] = warps
    done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env)
    return done.returncode, done.stdout, done.stderr


def direct(argv):
    name = Path(argv[0]).name
    results = {order: run(argv, *order) for order in ORDERS}
    first = results[ORDERS[0]]
    for order, result in results.items():
        if result[0] != 0 or result[2]:
            sys.exit(f"FAIL {name} under block order {order[0]} and warp order {order[1]}: exit {result[0]}\n"
                     f"{result[1][-2000:]}{result[2][-2000:]}")
        if result[1] != first[1]:
            sys.exit(f"FAIL {name} under block order {order[0]} and warp order {order[1]} printed other output than "
                     f"in the default order\n{result[1][-2000:]}")
    return f"{name} PASS: the same output and exit 0 under {len(ORDERS)} block and warp orders"


def script(argv):
    for order in ORDERS:
        result = run([sys.executable, "-IB", *argv], *order, timeout=900)
        if result[0] != 0:
            sys.exit(f"FAIL {argv[0]} under block order {order[0]} and warp order {order[1]}: exit {result[0]}\n"
                     f"{result[1][-2000:]}{result[2][-2000:]}")
    return f"{Path(argv[0]).parent.name} PASS: exit 0 under {len(ORDERS)} block and warp orders"


def control(binary):
    results = {order: run([str(binary)], *order) for order in ORDERS}
    distinct = set(results.values())
    if any(r[0] for r in results.values()) or len(distinct) < 2:
        sys.exit(f"FAIL the control gave {len(distinct)} result(s) under {len(ORDERS)} orders: the orders were not seen")
    return f"control PASS: {len(distinct)} different results under {len(ORDERS)} orders"


def installed(build_dir, build_type):
    with tempfile.TemporaryDirectory(prefix="cluster-schedule-orders-09-installed-") as tmp:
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
        lists = ["cmake_minimum_required(VERSION 3.16)\n", "project(cluster_schedule_orders_09_consumer LANGUAGES CXX)\n",
                 "find_package(cuda_emulator 0.2 REQUIRED)\n"]
        for name, (folder, _) in DIRECT.items():
            # Built where it is, so that its relative includes resolve as in the tree.
            source = (ROOT / "tests" / folder / "check.cpp").as_posix()
            lists.append(f'add_executable({name} "{source}")\ntarget_link_libraries({name} PRIVATE cuda_emulator::cuda_emulator)\n')
        shutil.copy2(HERE / "control.cpp", src / "control.cpp")
        lists.append("add_executable(control control.cpp)\ntarget_link_libraries(control PRIVATE cuda_emulator::cuda_emulator)\n")
        (src / "CMakeLists.txt").write_text("".join(lists))
        subprocess.run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}",
                        f"-DCMAKE_PREFIX_PATH={prefix}"], check=True, capture_output=True, text=True)
        built = subprocess.run(["cmake", "--build", str(bld), "--parallel", "4"], capture_output=True, text=True)
        if built.returncode != 0:
            sys.exit(f"FAIL the installed consumers did not build\n{built.stdout[-3000:]}{built.stderr[-3000:]}")
        for name in list(DIRECT) + ["control"]:
            shutil.move(str(bld / name), str(run_dir / name))
        shutil.rmtree(bld)
        shutil.rmtree(src)
        for name, (_, data) in DIRECT.items():
            direct([str(run_dir / name), *[str(ROOT / "tests" / d) for d in data]])
        control(run_dir / "control")
        print(f"relocated installed consumers ({build_type}) PASS: {len(DIRECT)} fixtures kept their output under "
              f"{len(ORDERS)} orders; the control's results differed between orders")


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--direct":
        print(direct(sys.argv[2:]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "--script":
        print(script(sys.argv[2:]))
    elif len(sys.argv) == 3 and sys.argv[1] == "--control":
        print(control(Path(sys.argv[2]).resolve()))
    elif len(sys.argv) == 4 and sys.argv[1] == "--installed":
        installed(Path(sys.argv[2]).resolve(), sys.argv[3] or "Release")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
