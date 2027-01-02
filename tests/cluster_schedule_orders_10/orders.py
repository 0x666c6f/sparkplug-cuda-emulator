# SPDX-License-Identifier: Apache-2.0
"""Run dsmem_ptx_engine under the emulator's block and warp orders, against what it printed on a GB10 (gb10.json).

    python3 -IB orders.py BINARY [--wrong-rank]      the stdout has the GB10's SHA-256 for that argument under every
                                                     order, with exit 0 and an empty stderr
    python3 -IB orders.py --control BINARY           cluster_schedule_orders_09's ticket control: its results have to
                                                     differ between the orders
    python3 -IB orders.py --installed BUILD_DIR CONFIG   both runs and the control, from a relocated install

gb10.json keeps the SHA-256 of both outputs of GB10 gpuq gate 2873, whose frozen source is the committed
tests/dsmem_ptx_engine/check.cpp byte for byte. The plain output is tests/dsmem_ptx_engine/gb10.txt."""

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
GB10 = json.loads((HERE / "gb10.json").read_text())["dsmem_ptx_engine"]
# (CUDA_EMU_BLOCK_ORDER, CUDA_EMU_WARP_ORDER); None: the variable is not set
ORDERS = [(None, None), ("ascending", "ascending"), ("descending", "descending"), ("seeded:5", "seeded:7"),
          ("seeded:11", "interleaved:3"), ("descending", "interleaved:1")]


def run(argv, blocks, warps):
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_EMU_BLOCK_ORDER", "CUDA_EMU_WARP_ORDER")}
    if blocks:
        env["CUDA_EMU_BLOCK_ORDER"] = blocks
    if warps:
        env["CUDA_EMU_WARP_ORDER"] = warps
    done = subprocess.run(argv, capture_output=True, text=True, timeout=300, env=env)
    return done.returncode, done.stdout, done.stderr


def fixture(binary, args):
    want = GB10["runs"][" ".join(args)]
    what = " ".join(["dsmem_ptx_engine", *args])
    for order in ORDERS:
        code, out, err = run([str(binary), *args], *order)
        if code != 0 or err:
            sys.exit(f"FAIL {what} under block order {order[0]} and warp order {order[1]}: exit {code}\n{err[-2000:]}")
        got = hashlib.sha256(out.encode()).hexdigest()
        if got != want["sha256"]:
            print(f"GB10 mismatch: expected={want['sha256']} observed={got}", flush=True)
            sys.exit(f"FAIL {what} under block order {order[0]} and warp order {order[1]} is not what the GB10 printed "
                     f"(gate {GB10['gate']})")
    return f"{what} PASS: the {want['lines']} lines of GB10 gate {GB10['gate']} under {len(ORDERS)} block and warp orders"


def control(binary):
    results = {order: run([str(binary)], *order) for order in ORDERS}
    distinct = set(results.values())
    if any(r[0] for r in results.values()) or len(distinct) < 2:
        sys.exit(f"FAIL the control gave {len(distinct)} result(s) under {len(ORDERS)} orders: the orders were not seen")
    return f"control PASS: {len(distinct)} different results under {len(ORDERS)} orders"


def installed(build_dir, build_type):
    with tempfile.TemporaryDirectory(prefix="cluster-schedule-orders-10-installed-") as tmp:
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
        if hashlib.sha256((ROOT / GB10["source"]).read_bytes()).hexdigest() != GB10["source_sha256"]:
            sys.exit(f"FAIL {GB10['source']} is not the source of GB10 gate {GB10['gate']}")
        shutil.copy2(ROOT / GB10["source"], src / "dsmem_ptx_engine.cpp")
        shutil.copy2(ROOT / "tests" / "cluster_schedule_orders_09" / "control.cpp", src / "control.cpp")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\nproject(cluster_schedule_orders_10_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(dsmem_ptx_engine dsmem_ptx_engine.cpp)\n"
            "target_link_libraries(dsmem_ptx_engine PRIVATE cuda_emulator::cuda_emulator)\n"
            "add_executable(control control.cpp)\ntarget_link_libraries(control PRIVATE cuda_emulator::cuda_emulator)\n")
        subprocess.run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}",
                        f"-DCMAKE_PREFIX_PATH={prefix}"], check=True, capture_output=True, text=True)
        built = subprocess.run(["cmake", "--build", str(bld), "--parallel", "2"], capture_output=True, text=True)
        if built.returncode != 0:
            sys.exit(f"FAIL the installed consumers did not build\n{built.stdout[-3000:]}{built.stderr[-3000:]}")
        for name in ("dsmem_ptx_engine", "control"):
            shutil.move(str(bld / name), str(run_dir / name))
        shutil.rmtree(bld)
        shutil.rmtree(src)
        fixture(run_dir / "dsmem_ptx_engine", [])
        fixture(run_dir / "dsmem_ptx_engine", ["--wrong-rank"])
        control(run_dir / "control")
        print(f"relocated installed consumers ({build_type}) PASS: both dsmem_ptx_engine runs gave their GB10 output "
              f"under {len(ORDERS)} orders; the control's results differed between orders")


def main():
    if len(sys.argv) >= 2 and sys.argv[1] not in ("--control", "--installed") and sys.argv[2:] in ([], ["--wrong-rank"]):
        print(fixture(Path(sys.argv[1]).resolve(), sys.argv[2:]))
    elif len(sys.argv) == 3 and sys.argv[1] == "--control":
        print(control(Path(sys.argv[2]).resolve()))
    elif len(sys.argv) == 4 and sys.argv[1] == "--installed":
        installed(Path(sys.argv[2]).resolve(), sys.argv[3] or "Release")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
