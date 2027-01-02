# SPDX-License-Identifier: Apache-2.0
"""Run cooperative-groups fixtures that need their own arguments or input under the emulator's block and warp orders,
against their GB10 captures.

    python3 -IB orders.py NAME BINARY       FIXTURES[NAME] gives the arguments, the stdin and the capture; the
                                            fixture's stdout has to equal the capture under every order, with exit
                                            status 0 and the same stderr
    python3 -IB orders.py --control BINARY  tickets.cu: its results have to differ between the orders
    python3 -IB orders.py --installed BUILD CONFIG
                                            every fixture of FIXTURES and the control, built from a relocated install of
                                            BUILD with find_package; one fixture's output checked against another
                                            fixture's capture has to be refused

The control shows that the orders do change the schedule: a kernel whose result depends on it gives different results."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CG = ROOT / "tests" / "cooperative_groups"

# name: (source below tests/cooperative_groups, compile definitions, arguments, stdin, capture below tests/cooperative_groups)
# stdin is None, ("file", path) or ("script", path): the bytes that `python3 -IB path --inputs` prints.
FIXTURES = {
    "async_copy": ("async_copy/fixture.cpp", [], [], None, "async_copy/async-copy-gb10.bin"),
    "cluster": ("cluster/cluster.cpp", ["CUDA_EMU_ENABLE_CLUSTER"], ["12", "1"], None, "cluster/cg-cluster-gb10.bin"),
    "coalesced_sync": ("coalesced_sync/fixture.cu", [], [], None, "coalesced_sync/gb10.bin"),
    "collectives_fp64": ("collectives/fp64_values.cpp", [], [], ("script", "collectives/check_fp64.py"),
                         "collectives/fp64-gb10.bin"),
    "collectives_scans": ("collectives/scans.cpp", [], [], None, "collectives/scan-gb10.bin"),
    "collectives_reduce_probe11": ("collectives/reduce_probe11.cpp", [], [], None, "collectives/reduce_probe11-gb10.bin"),
    "grid_query": ("grid_query/fixture.cpp", [], [], None, "grid_query/grid-query-gb10.bin"),
    "invoke": ("invoke/invoke.cpp", [], ["0"], ("file", "invoke/invoke-masks.bin"), "invoke/invoke-gb10.bin"),
    "multiwarp_collectives": ("multiwarp_collectives/fixture.cu", [], [], None, "multiwarp_collectives/gb10.bin"),
    "multiwarp_sync": ("multiwarp_sync/sync.cpp", [], [], None, "multiwarp_sync/sibling-sync-gb10.bin"),
    "multiwarp_tiles": ("multiwarp_tiles/metadata.cpp", [], [], None, "multiwarp_tiles/multiwarp-gb10.bin"),
    "sparse_partition": ("sparse_partition/fixture.cpp", [], [], None, "sparse_partition/sparse-partition-gb10.bin"),
    "sparse_sync": ("sparse_sync/fixture.cpp", [], [], None, "sparse_sync/sparse-sync-gb10.bin"),
}

# (CUDA_EMU_BLOCK_ORDER, CUDA_EMU_WARP_ORDER); None: the variable is not set
ORDERS = [(None, None), ("ascending", "ascending"), ("descending", "descending"), ("seeded:5", "seeded:7"),
          ("seeded:11", "interleaved:3"), ("descending", "interleaved:1")]


def run(argv, blocks, warps, stdin=b""):
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_EMU_BLOCK_ORDER", "CUDA_EMU_WARP_ORDER")}
    if blocks:
        env["CUDA_EMU_BLOCK_ORDER"] = blocks
    if warps:
        env["CUDA_EMU_WARP_ORDER"] = warps
    done = subprocess.run(argv, input=stdin, capture_output=True, timeout=300, env=env)
    return done.returncode, done.stdout, done.stderr


def stdin_of(spec):
    if spec is None:
        return b""
    kind, path = spec
    if kind == "file":
        return (CG / path).read_bytes()
    return subprocess.run([sys.executable, "-IB", str(CG / path), "--inputs"], capture_output=True, check=True).stdout


def fixture(binary, name, capture=None):
    _, _, args, stdin, own = FIXTURES[name]
    want = (CG / (capture or own)).read_bytes()
    data = stdin_of(stdin)
    results = {order: run([str(binary), *args], *order, data) for order in ORDERS}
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
    failed = [(order, r[0]) for order, r in results.items() if r[0]]
    if failed:
        sys.exit(f"FAIL the control exited with an error: {failed}")
    distinct = set(results.values())
    if len(distinct) < 2:
        sys.exit(f"FAIL the control gave {len(distinct)} result(s) under {len(ORDERS)} orders: the orders were not seen")
    return f"control PASS: {len(distinct)} different results under {len(ORDERS)} orders"


def installed(build_dir, build_type):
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
        sources = {name: CG / spec[0] for name, spec in FIXTURES.items()}
        sources["tickets"] = HERE / "tickets.cu"
        for name, source in sources.items():
            # The sources stay where they are, so that headers beside them (async_copy's cpu_adapter.h) are found.
            if source.suffix == ".cu":
                lists.append(f'set_source_files_properties("{source}" PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x c++")\n')
            lists.append(f'add_executable({name} "{source}")\n'
                         f"target_link_libraries({name} PRIVATE cuda_emulator::cuda_emulator)\n")
            defines = FIXTURES[name][1] if name in FIXTURES else []
            if defines:
                lists.append(f"target_compile_definitions({name} PRIVATE {' '.join(defines)})\n")
        (src / "CMakeLists.txt").write_text("".join(lists))
        for step in (["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}",
                      f"-DCMAKE_PREFIX_PATH={prefix}"], ["cmake", "--build", str(bld), "--parallel", "4"]):
            done = subprocess.run(step, capture_output=True, text=True)
            if done.returncode:
                sys.exit(f"FAIL {' '.join(step[:2])}\n{done.stdout[-3000:]}{done.stderr[-3000:]}")
        for name in FIXTURES:
            problem = fixture(bld / name, name)
            if problem:
                sys.exit(f"relocated install: {problem}")
        # A mutant: one fixture's output held to another fixture's capture.
        names = list(FIXTURES)
        if fixture(bld / names[2], names[2], FIXTURES[names[8]][4]) is None:
            sys.exit(f"FAIL {names[2]} passed against the capture of {names[8]}")
        print(control(bld / "tickets"))
        print(f"relocated install ({build_type}) PASS: {len(FIXTURES)} fixtures gave their GB10 bytes under "
              f"{len(ORDERS)} orders; another fixture's capture was refused")


def main():
    args = sys.argv[1:]
    if len(args) == 2 and args[0] == "--control":
        print(control(args[1]))
    elif len(args) == 3 and args[0] == "--installed":
        installed(Path(args[1]).resolve(), args[2] or "Release")
    elif len(args) == 2 and args[0] in FIXTURES:
        problem = fixture(args[1], args[0])
        if problem:
            sys.exit(problem)
        print(f"{args[0]} PASS: {len((CG / FIXTURES[args[0]][4]).read_bytes())} GB10 bytes under {len(ORDERS)} "
              "block and warp orders")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
