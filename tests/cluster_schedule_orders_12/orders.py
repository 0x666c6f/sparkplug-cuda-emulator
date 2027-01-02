# SPDX-License-Identifier: Apache-2.0
"""Run cluster_driver_preferred_dim under the emulator's block and warp orders, against GB10 gate 2485.

    python3 -IB orders.py BINARY                         under every order: the probe's stdout has the SHA-256 of the
                                                         GB10's lines (gb10.json) with exit 0 and an empty stderr, and
                                                         the fixture's own replay.py (line count, 7 refused launches,
                                                         changed-status guard) passes
    python3 -IB orders.py --control BINARY               cluster_schedule_orders_09's ticket control: its results have to
                                                         differ between the orders
    python3 -IB orders.py --installed BUILD_DIR CONFIG   the probe and the control, from a relocated install

gb10.json pins the SHA-256 of the committed gb10-2485.txt, the output of GB10 gate 2485 (two identical runs) for the
committed probe.cpp, whose SHA-256 it also pins."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GB10 = json.loads((HERE / "gb10.json").read_text())
REPLAY = ROOT / "tests" / "cluster_driver_preferred_dim" / "replay.py"
# (CUDA_EMU_BLOCK_ORDER, CUDA_EMU_WARP_ORDER); None: the variable is not set
ORDERS = [(None, None), ("ascending", "ascending"), ("descending", "descending"), ("seeded:5", "seeded:7"),
          ("seeded:11", "interleaved:3"), ("descending", "interleaved:1")]


def env_of(blocks, warps):
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_EMU_BLOCK_ORDER", "CUDA_EMU_WARP_ORDER")}
    if blocks:
        env["CUDA_EMU_BLOCK_ORDER"] = blocks
    if warps:
        env["CUDA_EMU_WARP_ORDER"] = warps
    return env


def run(argv, blocks, warps):
    done = subprocess.run(argv, capture_output=True, text=True, timeout=300, env=env_of(blocks, warps))
    return done.returncode, done.stdout, done.stderr


def pinned():
    for path, want in ((GB10["source"], GB10["source_sha256"]), (GB10["golden"], GB10["sha256"])):
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != want:
            sys.exit(f"FAIL {path} is not the file of GB10 gate {GB10['gate']} pinned in gb10.json")


def fixture(binary):
    pinned()
    for order in ORDERS:
        code, out, err = run([str(binary)], *order)
        if code != 0 or err:
            sys.exit(f"FAIL the probe under block order {order[0]} and warp order {order[1]}: exit {code}\n{err[-2000:]}")
        got = hashlib.sha256(out.encode()).hexdigest()
        if got != GB10["sha256"]:
            print(f"GB10 mismatch: expected={GB10['sha256']} observed={got}", flush=True)
            sys.exit(f"FAIL the probe under block order {order[0]} and warp order {order[1]} is not what the GB10 printed "
                     f"(gate {GB10['gate']})\n{out[-2000:]}")
        guards = subprocess.run([sys.executable, "-IB", str(REPLAY), str(binary)], capture_output=True, text=True,
                                timeout=300, env=env_of(*order))
        if guards.returncode != 0:
            sys.exit(f"FAIL under block order {order[0]} and warp order {order[1]}: the guards of replay.py failed\n"
                     f"{guards.stdout[-2000:]}{guards.stderr[-2000:]}")
    return (f"cluster_driver_preferred_dim PASS: the {GB10['lines']} lines of GB10 gate {GB10['gate']} and the guards "
            f"under {len(ORDERS)} block and warp orders")


def control(binary):
    results = {order: run([str(binary)], *order) for order in ORDERS}
    distinct = set(results.values())
    if any(r[0] for r in results.values()) or len(distinct) < 2:
        sys.exit(f"FAIL the control gave {len(distinct)} result(s) under {len(ORDERS)} orders: the orders were not seen")
    return f"control PASS: {len(distinct)} different results under {len(ORDERS)} orders"


def installed(build_dir, build_type):
    with tempfile.TemporaryDirectory(prefix="cluster-schedule-orders-12-installed-") as tmp:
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
        pinned()
        shutil.copy2(ROOT / GB10["source"], src / "probe.cpp")
        shutil.copy2(ROOT / "tests" / "cluster_schedule_orders_09" / "control.cpp", src / "control.cpp")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\nproject(cluster_schedule_orders_12_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_driver_preferred_dim probe.cpp)\n"
            "target_link_libraries(cluster_driver_preferred_dim PRIVATE cuda_emulator::cuda_emulator)\n"
            "add_executable(control control.cpp)\ntarget_link_libraries(control PRIVATE cuda_emulator::cuda_emulator)\n")
        subprocess.run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}",
                        f"-DCMAKE_PREFIX_PATH={prefix}"], check=True, capture_output=True, text=True)
        built = subprocess.run(["cmake", "--build", str(bld), "--parallel", "2"], capture_output=True, text=True)
        if built.returncode != 0:
            sys.exit(f"FAIL the installed consumers did not build\n{built.stdout[-3000:]}{built.stderr[-3000:]}")
        for name in ("cluster_driver_preferred_dim", "control"):
            shutil.move(str(bld / name), str(run_dir / name))
        shutil.rmtree(bld)
        shutil.rmtree(src)
        fixture(run_dir / "cluster_driver_preferred_dim")
        control(run_dir / "control")
        print(f"relocated installed consumers ({build_type}) PASS: the probe gave its GB10 lines and guards under "
              f"{len(ORDERS)} orders; the control's results differed between orders")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--control":
        print(control(Path(sys.argv[2]).resolve()))
    elif len(sys.argv) == 4 and sys.argv[1] == "--installed":
        installed(Path(sys.argv[2]).resolve(), sys.argv[3] or "Release")
    elif len(sys.argv) == 2:
        print(fixture(Path(sys.argv[1]).resolve()))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
