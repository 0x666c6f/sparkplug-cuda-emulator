# SPDX-License-Identifier: Apache-2.0
"""Run a cluster fixture under the emulator's block and warp orders, and require the same result from each.

    python3 -IB orders.py BINARY [ARG...]            the fixture's output has to have the SHA-256 that its program
                                                     printed on a GB10 (gb10.json, 5 identical runs) under every
                                                     order, with exit status 0 and the same stderr
    python3 -IB orders.py --control BINARY [ARG...]  control.cpp: its results have to differ between the orders

The control shows that the orders do change the schedule of cluster
launches: a kernel whose result depends on it gives different results under them."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

GB10 = json.loads((Path(__file__).resolve().parent / "gb10.json").read_text())["stdout_sha256"]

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


def main():
    control = len(sys.argv) > 1 and sys.argv[1] == "--control"
    argv = sys.argv[2:] if control else sys.argv[1:]
    if not argv:
        sys.exit(__doc__)
    results = {order: run(argv, *order) for order in ORDERS}
    name = os.path.basename(argv[0])
    if control:
        distinct = {r for r in results.values()}
        if any(r[0] for r in results.values()) or len(distinct) < 2:
            sys.exit(f"FAIL the control gave {len(distinct)} result(s) under {len(ORDERS)} orders: the orders were not seen")
        print(f"control PASS: {len(distinct)} different results under {len(ORDERS)} orders")
        return
    first = results[ORDERS[0]]
    if first[0] != 0:
        sys.exit(f"FAIL {name} exit {first[0]} in the default order\n{first[2]}")
    want = GB10[name]
    for order, result in results.items():
        if hashlib.sha256(result[1].encode()).hexdigest() != want:
            sys.exit(f"FAIL {name} under block order {order[0]} and warp order {order[1]} is not what the GB10 printed\n{result[1][:2000]}")
        if result != first:
            sys.exit(f"FAIL {name} under block order {order[0]} and warp order {order[1]} differs from the default order "
                     f"(exit {result[0]} vs {first[0]})\n{result[2][:2000]}")
    print(f"{name} PASS: the GB10's {len(first[1].splitlines())} lines under {len(ORDERS)} block and warp orders")


if __name__ == "__main__":
    main()
