# SPDX-License-Identifier: Apache-2.0
"""cluster_dsmem_5x1x2_zpartner against GB10 gpuq job 4340, under the 6 block and warp orders of
tests/cluster_schedule_orders/orders.py.

    python3 -IB gb10.py BINARY GB10_TXT

gb10.txt holds the 40 records of --capture (exit 0) and the 40 of --capture --wrong-peer (exit 1) that a GB10
printed, each repetition byte-identical. Under every order the binary has to print exactly those records, with
the same exit statuses and the FAIL count 752 of 3520 for the control. The wrong-peer records have to differ from
the right ones in all 40 blocks, so the control is seen by the comparison."""

import os
import subprocess
import sys

ORDERS = [(None, None), ("ascending", "ascending"), ("descending", "descending"), ("seeded:5", "seeded:7"),
          ("seeded:11", "interleaved:3"), ("descending", "interleaved:1")]
SUMMARY = ("cluster_dsmem_5x1x2_zpartner: 40 blocks in 4 non-portable 5x1x2 clusters, z-partner stores and "
           "next-rank loads of 8 words with guards, 3520 words")
WRONG = "FAIL: 752 of 3520 words differ from the intended peers"


def run(argv, blocks, warps):
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_EMU_BLOCK_ORDER", "CUDA_EMU_WARP_ORDER")}
    if blocks:
        env["CUDA_EMU_BLOCK_ORDER"] = blocks
    if warps:
        env["CUDA_EMU_WARP_ORDER"] = warps
    done = subprocess.run(argv, capture_output=True, text=True, timeout=60, env=env)
    return done.returncode, done.stdout.splitlines(), done.stderr.splitlines()


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    binary, golden = sys.argv[1], [l for l in open(sys.argv[2]).read().splitlines() if l and not l.startswith("#")]
    right = [l for l in golden if l.startswith("BLOCK zpartner ")]
    wrong = [l for l in golden if l.startswith("BLOCK wrong-peer ")]
    if len(right) != 40 or len(wrong) != 40 or len(golden) != 80 or \
            any(len(l.split()) != 3 + 88 for l in golden):
        sys.exit("FAIL gb10.txt is not 40 + 40 complete records of 88 words")
    differ = sum(a.split()[3:] != b.split()[3:] for a, b in zip(right, wrong))
    if differ != 40:
        sys.exit(f"FAIL the GB10's wrong-peer records differ from the right ones in {differ} of 40 blocks")
    for blocks, warps in ORDERS:
        label = f"block order {blocks} and warp order {warps}"
        code, out, err = run([binary, "--capture"], blocks, warps)
        if code != 0 or err or out != right + [SUMMARY]:
            sys.exit(f"FAIL {label}: the right run is not the GB10's (exit {code}, {len(out)} lines)\n" + "\n".join(err[:5]))
        code, out, err = run([binary, "--capture", "--wrong-peer"], blocks, warps)
        if code != 1 or err != [WRONG] or out != wrong:
            sys.exit(f"FAIL {label}: the wrong-peer run is not the GB10's (exit {code}, {len(out)} lines)\n" + "\n".join(err[:5]))
    print(f"cluster_dsmem_5x1x2_zpartner_gb10 PASS: the GB10's 40 right and 40 wrong-peer records (job 4340) "
          f"under {len(ORDERS)} orders; the control differs in all 40 blocks ({WRONG[6:]})")


if __name__ == "__main__":
    main()
