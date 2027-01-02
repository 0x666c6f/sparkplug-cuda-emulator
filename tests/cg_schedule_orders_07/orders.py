# SPDX-License-Identifier: Apache-2.0
"""Run cooperative-groups fixtures under the emulator's block and warp orders, against their GB10 captures.

    python3 -IB orders.py BINARY CAPTURE        the fixture's stdout has to equal CAPTURE, the bytes its unchanged source
                                                printed on a GB10, under every order, with exit status 0 and the same
                                                stderr
    python3 -IB orders.py --control BINARY      tickets.cu: its results have to differ between the orders
    python3 -IB orders.py --installed BUILD CONFIG LIBCUDACXX
                                                every fixture of FOLDERS and the control, built from a relocated install
                                                of BUILD with find_package; one fixture's output checked against another
                                                fixture's capture has to be refused; LIBCUDACXX is the libcu++
                                                include folder that the fixtures' <cuda/atomic> comes from

The control shows that the orders do change the schedule: a kernel whose result depends on it gives different results."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FOLDERS = ["async_reduce", "sparse_async_atomic_store", "sparse_async_ref", "sparse_async_ref_store",
           "sparse_async_update", "sparse_signed_atomic_store", "sparse_signed_max_store", "sparse_signed_min_store",
           "sparse_signed_update", "sparse_unsigned_ref_and_update", "sparse_unsigned_ref_max_update",
           "sparse_unsigned_ref_min_update", "sparse_unsigned_ref_or_update", "sparse_unsigned_ref_xor_update"]

# (CUDA_EMU_BLOCK_ORDER, CUDA_EMU_WARP_ORDER); None: the variable is not set
ORDERS = [(None, None), ("ascending", "ascending"), ("descending", "descending"), ("seeded:5", "seeded:7"),
          ("seeded:11", "interleaved:3"), ("descending", "interleaved:1")]


def run(argv, blocks, warps):
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_EMU_BLOCK_ORDER", "CUDA_EMU_WARP_ORDER")}
    if blocks:
        env["CUDA_EMU_BLOCK_ORDER"] = blocks
    if warps:
        env["CUDA_EMU_WARP_ORDER"] = warps
    done = subprocess.run(argv, capture_output=True, timeout=300, env=env)
    return done.returncode, done.stdout, done.stderr


def fixture(binary, capture, name):
    want = Path(capture).read_bytes()
    results = {order: run([str(binary)], *order) for order in ORDERS}
    first = results[ORDERS[0]]
    if first[0] != 0:
        return f"FAIL {name} exit {first[0]} in the default order\n{first[2][:2000].decode(errors='replace')}"
    for order, result in results.items():
        if result[1] != want:
            return f"FAIL {name} under block order {order[0]} and warp order {order[1]} is not what the GB10 printed"
        if result != first:
            return (f"FAIL {name} under block order {order[0]} and warp order {order[1]} differs from the default order "
                    f"(exit {result[0]} vs {first[0]})")
    return None


def control(binary):
    results = {order: run([str(binary)], *order) for order in ORDERS}
    distinct = set(results.values())
    failed = [(order, r[0]) for order, r in results.items() if r[0]]
    if failed:
        sys.exit(f"FAIL the control exited with an error: {failed}")
    if len(distinct) < 2:
        sys.exit(f"FAIL the control gave {len(distinct)} result(s) under {len(ORDERS)} orders: the orders were not seen")
    return f"control PASS: {len(distinct)} different results under {len(ORDERS)} orders"


def capture_of(name):
    return ROOT / "tests" / "cooperative_groups" / name / "gb10.bin"


def installed(build_dir, build_type, libcudacxx):
    with tempfile.TemporaryDirectory(prefix="cg-schedule-orders-installed-") as tmp:
        work = Path(tmp)
        stage, prefix = work / "stage-prefix", work / "relocated-package"
        src, bld = work / "consumer", work / "consumer-build"
        src.mkdir()
        subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(stage), "--config", build_type],
                       check=True, capture_output=True)
        shutil.move(str(stage), str(prefix))
        lists = ["cmake_minimum_required(VERSION 3.16)\n", "project(cg_schedule_orders_consumer LANGUAGES CXX)\n",
                 "find_package(cuda_emulator 0.2 CONFIG REQUIRED)\n"]
        for name in FOLDERS + ["tickets"]:
            folder = ROOT / "tests" / "cooperative_groups" / name
            source = HERE / "tickets.cu" if name == "tickets" else next(
                folder / f for f in ("fixture.cu", "fixture.cpp") if (folder / f).is_file())
            copy = f"{name}{source.suffix}"
            shutil.copy2(source, src / copy)
            if source.suffix == ".cu":
                lists.append(f'set_source_files_properties({copy} PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x c++")\n')
            lists.append(f"add_executable({name} {copy})\n"
                         f"target_link_libraries({name} PRIVATE cuda_emulator::cuda_emulator)\n")
            if name != "tickets":
                lists.append(f"target_compile_definitions({name} PRIVATE CCCL_DISABLE_FP16_SUPPORT)\n"
                             f'target_include_directories({name} SYSTEM PRIVATE "{libcudacxx}")\n')
        (src / "CMakeLists.txt").write_text("".join(lists))
        for step in (["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}",
                      f"-DCMAKE_PREFIX_PATH={prefix}"], ["cmake", "--build", str(bld), "--parallel", "4"]):
            done = subprocess.run(step, capture_output=True, text=True)
            if done.returncode:
                sys.exit(f"FAIL {' '.join(step[:2])}\n{done.stdout[-3000:]}{done.stderr[-3000:]}")
        for name in FOLDERS:
            problem = fixture(bld / name, capture_of(name), name)
            if problem:
                sys.exit(f"relocated install: {problem}")
        # A mutant: the first fixture's output held to the second fixture's capture.
        if fixture(bld / FOLDERS[0], capture_of(FOLDERS[1]), FOLDERS[0]) is None:
            sys.exit(f"FAIL {FOLDERS[0]} passed against the capture of {FOLDERS[1]}")
        print(control(bld / "tickets"))
        print(f"relocated install ({build_type}) PASS: {len(FOLDERS)} fixtures gave their GB10 bytes under "
              f"{len(ORDERS)} orders; another fixture's capture was refused")


def main():
    args = sys.argv[1:]
    if len(args) == 2 and args[0] == "--control":
        print(control(args[1]))
    elif len(args) == 4 and args[0] == "--installed":
        installed(Path(args[1]).resolve(), args[2] or "Release", Path(args[3]).resolve())
    elif len(args) == 2:
        problem = fixture(args[0], args[1], os.path.basename(args[0]))
        if problem:
            sys.exit(problem)
        print(f"{os.path.basename(args[0])} PASS: {len(Path(args[1]).read_bytes())} GB10 bytes under {len(ORDERS)} "
              "block and warp orders")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
