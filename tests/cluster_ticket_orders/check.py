# SPDX-License-Identifier: Apache-2.0
"""The ticket order of cluster_schedule_orders_09's control under each block and warp order of the emulator.

    python3 -IB check.py BINARY                  under each of the 6 orders the tickets are exactly those in
                                                 emulator.json, and every ticket list, the GB10's included, gives each
                                                 cluster of 4 the tickets 0 to 3 once
    python3 -IB check.py --wrong-order BINARY    each order's tickets held to every other order's list (with a
                                                 different list) are refused

In each cluster of 4 blocks, thread 0 of every block takes a ticket with atomicAdd on rank 0's shared counter after the
cluster barrier (tests/cluster_schedule_orders_09/control.cpp; its kernel is the source of GB10 gate 2585, which differs
only in the comment of line 2). CUDA promises no order of the blocks, so a GB10 fixes only the structure: gb10-2585.txt
has 20 runs, all with exit 0 and one ticket list. emulator.json is the emulator's own schedule enumeration: which block
arrives first under each order. It is not a GB10 golden."""

import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess

HERE = Path(__file__).resolve().parent
EXPECTED = json.loads((HERE / "emulator.json").read_text())
ORDERS = {"default/default": (None, None), "ascending/ascending": ("ascending", "ascending"),
          "descending/descending": ("descending", "descending"), "seeded:5/seeded:7": ("seeded:5", "seeded:7"),
          "seeded:11/interleaved:3": ("seeded:11", "interleaved:3"),
          "descending/interleaved:1": ("descending", "interleaved:1")}
BLOCKS, CLUSTER = 64, 4


def run(binary, blocks, warps):
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_EMU_BLOCK_ORDER", "CUDA_EMU_WARP_ORDER")}
    if blocks:
        env["CUDA_EMU_BLOCK_ORDER"] = blocks
    if warps:
        env["CUDA_EMU_WARP_ORDER"] = warps
    done = subprocess.run([str(binary)], capture_output=True, text=True, timeout=120, env=env)
    if done.returncode or done.stderr:
        sys.exit(f"FAIL the ticket kernel under {blocks}/{warps}: exit {done.returncode}\n{done.stderr[-2000:]}")
    return done.stdout.strip()


def valid(line, what):
    words = line.split()
    if words[0] != "TICKETS" or len(words) != BLOCKS + 1:
        sys.exit(f"FAIL {what}: not a list of {BLOCKS} tickets: {line[:200]}")
    tickets = [int(w) for w in words[1:]]
    for c in range(0, BLOCKS, CLUSTER):
        if sorted(tickets[c:c + CLUSTER]) != list(range(CLUSTER)):
            sys.exit(f"FAIL {what}: cluster {c // CLUSTER} has tickets {tickets[c:c + CLUSTER]}, not 0 to {CLUSTER - 1} once")


def gb10():
    lines = (HERE / "gb10-2585.txt").read_text().split("\n")
    runs = {l.split(None, 1)[1]: int(l.split()[0]) for l in lines if l.strip()}
    if runs.get("exit 0") != 20 or len(runs) != 2:
        sys.exit("FAIL gb10-2585.txt is not 20 runs with exit 0 and one ticket list")
    line = next(k for k in runs if k.startswith("TICKETS"))
    if runs[line] != 20:
        sys.exit("FAIL gb10-2585.txt does not have one ticket list in all 20 runs")
    valid(line, "GB10 gate 2585")
    return line


def mismatch(want, got):
    digest = lambda s: hashlib.sha256(s.encode()).hexdigest()
    return f"mismatch: expected={digest(want)} observed={digest(got)}"


def nominal(binary):
    gb10()
    for name, order in ORDERS.items():
        got = run(binary, *order)
        valid(got, f"the emulator under {name}")
        if got != EXPECTED[name]:
            print(mismatch(EXPECTED[name], got), flush=True)
            sys.exit(f"FAIL the tickets under {name} are not the emulator's recorded order\n  want {EXPECTED[name]}\n  got  {got}")
    distinct = len(set(EXPECTED.values()))
    print(f"cluster_ticket_orders PASS: {len(ORDERS)} orders gave their recorded tickets ({distinct} different lists); "
          f"every list and GB10 gate 2585's give each cluster of {CLUSTER} the tickets 0 to {CLUSTER - 1} once")


def wrong_order(binary):
    refused = 0
    for name, order in ORDERS.items():
        got = run(binary, *order)
        for other, want in EXPECTED.items():
            if want == EXPECTED[name]:
                continue
            if got == want:
                sys.exit(f"FAIL the tickets under {name} equal those recorded for {other}: the orders are not told apart")
            refused += 1
    if refused < 20:
        sys.exit(f"FAIL only {refused} wrong-order comparisons were refused")
    print(f"wrong-order control PASS: {refused} comparisons of an order's tickets with another order's list were refused")


def main():
    if len(sys.argv) == 2:
        nominal(Path(sys.argv[1]).resolve())
    elif len(sys.argv) == 3 and sys.argv[1] == "--wrong-order":
        wrong_order(Path(sys.argv[2]).resolve())
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
