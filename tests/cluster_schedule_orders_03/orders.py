# SPDX-License-Identifier: Apache-2.0
"""Run cluster fixtures under the emulator's block and warp orders, against what their programs printed on a GB10.

    python3 -IB orders.py BINARY                     one fixture: under every order, the record lines of its --capture
                                                     output have to have the SHA-256 of the same lines of its GB10 gate
                                                     (gb10.json, checked against the committed golden file), and its last line has to be its summary, with exit
                                                     status 0 and an empty stderr
    python3 -IB orders.py --control BINARY           control.cpp: its results have to differ between the orders
    python3 -IB orders.py --installed BUILD_DIR CONFIG  every fixture and the control, from a relocated install

gb10.json keeps, for each fixture, the gate and the SHA-256 of the first `records` lines of its gb10-<gate>.txt: what
the GB10 printed for the run that --capture replays. The fixture's own installed test compares the same lines."""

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
# (CUDA_EMU_BLOCK_ORDER, CUDA_EMU_WARP_ORDER); None: the variable is not set
ORDERS = [(None, None), ("ascending", "ascending"), ("descending", "descending"), ("seeded:5", "seeded:7"),
          ("seeded:11", "interleaved:3"), ("descending", "interleaved:1")]
RACES = set()  # every fixture here links cuda_emulator::cuda_emulator


def run(argv, blocks, warps):
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_EMU_BLOCK_ORDER", "CUDA_EMU_WARP_ORDER")}
    if blocks:
        env["CUDA_EMU_BLOCK_ORDER"] = blocks
    if warps:
        env["CUDA_EMU_WARP_ORDER"] = warps
    done = subprocess.run(argv, capture_output=True, text=True, timeout=300, env=env)
    return done.returncode, done.stdout, done.stderr


def fixture(binary, name):
    want = GB10[name]["sha256"]
    golden = (ROOT / "tests" / name / GB10[name]["golden"]).read_text().splitlines(keepends=True)
    if hashlib.sha256("".join(golden[:GB10[name]["records"]]).encode()).hexdigest() != want:
        sys.exit(f"FAIL {name}: gb10.json does not hold the digest of its committed {GB10[name]['golden']}")
    results = {order: run([str(binary), "--capture"], *order) for order in ORDERS}
    first = results[ORDERS[0]]
    if first[0] != 0:
        sys.exit(f"FAIL {name} exit {first[0]} in the default order\n{first[2]}")
    for order, result in results.items():
        lines = result[1].splitlines()
        records = "".join(line + "\n" for line in lines[:-1])
        if result[2] or lines[-1:] != [GB10[name]["summary"]] or hashlib.sha256(records.encode()).hexdigest() != want:
            sys.exit(f"FAIL {name} under block order {order[0]} and warp order {order[1]} is not what the GB10 printed "
                     f"(gate {GB10[name]['gate']})\n{result[1][:2000]}{result[2][:2000]}")
        if result != first:
            sys.exit(f"FAIL {name} under block order {order[0]} and warp order {order[1]} differs from the default order")
    return f"{name} PASS: the {GB10[name]['records']} records of GB10 gate {GB10[name]['gate']} under {len(ORDERS)} block and warp orders"


def control(binary):
    results = {order: run([str(binary)], *order) for order in ORDERS}
    distinct = set(results.values())
    if any(r[0] for r in results.values()) or len(distinct) < 2:
        sys.exit(f"FAIL the control gave {len(distinct)} result(s) under {len(ORDERS)} orders: the orders were not seen")
    return f"control PASS: {len(distinct)} different results under {len(ORDERS)} orders"


def installed(build_dir, build_type):
    with tempfile.TemporaryDirectory(prefix="cluster-schedule-orders-03-installed-") as tmp:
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
        lists = ["cmake_minimum_required(VERSION 3.16)\n", "project(cluster_schedule_orders_03_consumer LANGUAGES CXX)\n",
                 "find_package(cuda_emulator 0.2 REQUIRED)\n"]
        for name in GB10:
            shutil.copy2(ROOT / "tests" / name / "check.cpp", src / f"{name}.cpp")
            library = "races" if name in RACES else "cuda_emulator"
            lists.append(f"add_executable({name} {name}.cpp)\ntarget_link_libraries({name} PRIVATE cuda_emulator::{library})\n")
        shutil.copy2(HERE / "control.cpp", src / "control.cpp")
        lists.append("add_executable(control control.cpp)\ntarget_link_libraries(control PRIVATE cuda_emulator::cuda_emulator)\n")
        (src / "CMakeLists.txt").write_text("".join(lists))
        subprocess.run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}",
                        f"-DCMAKE_PREFIX_PATH={prefix}"], check=True, capture_output=True, text=True)
        subprocess.run(["cmake", "--build", str(bld), "--parallel", "4"], check=True, capture_output=True, text=True)
        for name in list(GB10) + ["control"]:
            shutil.move(str(bld / name), str(run_dir / name))
        shutil.rmtree(bld)
        shutil.rmtree(src)
        for name in GB10:
            fixture(run_dir / name, name)
        control(run_dir / "control")
        print(f"relocated installed consumers ({build_type}) PASS: {len(GB10)} fixtures under {len(ORDERS)} orders "
              "gave their GB10 output; the control's results differed between orders")


def main():
    if len(sys.argv) == 2:
        binary = Path(sys.argv[1]).resolve()
        print(fixture(binary, binary.name))
    elif len(sys.argv) == 3 and sys.argv[1] == "--control":
        print(control(Path(sys.argv[2]).resolve()))
    elif len(sys.argv) == 4 and sys.argv[1] == "--installed":
        installed(Path(sys.argv[2]).resolve(), sys.argv[3] or "Release")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
