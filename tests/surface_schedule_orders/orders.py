# SPDX-License-Identifier: Apache-2.0
"""Run a surface scenario of probe.cpp under the emulator's block and warp orders, and require the GB10's bytes from each.

    python3 -IB orders.py BINARY SCENARIO        stdout equals the scenario's part of gb10_stdout.txt (GB10 gate job 3032,
                                                 5 identical runs) under all 6 orders, with exit status 0
    python3 -IB orders.py --control BINARY       control.cpp: its results have to differ between the orders
    python3 -IB orders.py --damaged BINARY       a capture with one changed nibble has to be refused, for every scenario
    python3 -IB orders.py --installed BUILD-DIR [CONFIG]
                                                 the same for every scenario, from a consumer built on a relocated install"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (CUDA_EMU_BLOCK_ORDER, CUDA_EMU_WARP_ORDER); None: the variable is not set
ORDERS = [(None, None), ("ascending", "ascending"), ("descending", "descending"), ("seeded:5", "seeded:7"),
          ("seeded:11", "interleaved:3"), ("descending", "interleaved:1")]


def gb10():
    parts, name = {}, None
    for line in (HERE / "gb10_stdout.txt").read_text().splitlines(keepends=True):
        if line.startswith("#"):
            continue
        if line.startswith("scenario "):
            name = line.split()[1]
            parts[name] = ""
        parts[name] += line
    if len(parts) != 8:
        sys.exit(f"FAIL expected 8 GB10 scenarios, got {len(parts)}")
    return parts


def run(argv, blocks, warps):
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_EMU_BLOCK_ORDER", "CUDA_EMU_WARP_ORDER")}
    if blocks:
        env["CUDA_EMU_BLOCK_ORDER"] = blocks
    if warps:
        env["CUDA_EMU_WARP_ORDER"] = warps
    done = subprocess.run([str(a) for a in argv], capture_output=True, text=True, timeout=300, env=env)
    return done.returncode, done.stdout, done.stderr


def scenario(binary, name, want):
    """None when every order gives the GB10's bytes, else what differs."""
    for order in ORDERS:
        code, out, err = run([binary, name], *order)
        if code != 0:
            return f"{name} exit {code} under block order {order[0]} and warp order {order[1]}\n{err[:2000]}"
        if out != want:
            return f"{name} under block order {order[0]} and warp order {order[1]} is not what the GB10 printed"
    return None


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    parts = gb10()
    if args[0] == "--control":
        results = {run([args[1]], *order) for order in ORDERS}
        if any(r[0] for r in results) or len(results) < 2:
            sys.exit(f"FAIL the control gave {len(results)} result(s) under {len(ORDERS)} orders: the orders were not seen")
        print(f"control PASS: {len(results)} different results under {len(ORDERS)} orders")
        return
    if args[0] == "--damaged":
        for name, want in parts.items():
            i = len(want) // 2
            while want[i] not in "0123456789abcdef":
                i += 1
            damaged = want[:i] + ("0" if want[i] != "0" else "1") + want[i + 1:]
            if scenario(args[1], name, damaged) is None:
                sys.exit(f"FAIL {name}: a capture with one changed nibble was not refused")
        print(f"damaged PASS: a capture with one changed nibble is refused for all {len(parts)} scenarios")
        return
    if args[0] == "--installed":
        build, config = Path(args[1]).resolve(), args[2] if len(args) > 2 else ""
        with tempfile.TemporaryDirectory(prefix="surface_schedule_orders_") as tmp:
            work = Path(tmp)
            staged, prefix, out = work / "staged", work / "relocated", work / "consumer-build"
            cmd = ["cmake", "--install", str(build), "--prefix", str(staged)] + (["--config", config] if config else [])
            subprocess.run(cmd, check=True, capture_output=True)
            shutil.copytree(staged, prefix)
            shutil.rmtree(staged)
            subprocess.run(["cmake", "-S", str(HERE / "consumer"), "-B", str(out), f"-DCMAKE_PREFIX_PATH={prefix}",
                            f"-DCMAKE_BUILD_TYPE={config or 'Release'}"], check=True, capture_output=True)
            subprocess.run(["cmake", "--build", str(out)], check=True, capture_output=True)
            for name, want in parts.items():
                diff = scenario(out / "surface_schedule_orders_consumer", name, want)
                if diff:
                    sys.exit(f"FAIL installed: {diff}")
        print(f"installed PASS: all {len(parts)} scenarios give the GB10's bytes under {len(ORDERS)} orders from a relocated install")
        return
    binary, name = args
    if name not in parts:
        sys.exit(f"FAIL no GB10 capture of {name}")
    diff = scenario(binary, name, parts[name])
    if diff:
        sys.exit(f"FAIL {diff}")
    print(f"{name} PASS: the GB10's {len(parts[name].splitlines())} lines under {len(ORDERS)} block and warp orders")


if __name__ == "__main__":
    main()
