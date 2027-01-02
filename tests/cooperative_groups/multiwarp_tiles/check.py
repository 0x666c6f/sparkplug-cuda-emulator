# SPDX-License-Identifier: Apache-2.0
"""Check each CPU lane's metadata against an independently enumerated oracle."""
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<12I")
MODES = ("ascending", "descending", "seeded:17")


def layout(width, groups):
    return [(width, rank, group, groups)
            for group in range(groups) for rank in range(width)]


def oracle():
    rows = []
    for block in (256, 384):
        direct = layout(64, block // 64)
        parents = layout(128, block // 128)
        nested = layout(64, 2) * (block // 128)
        rows.extend([a + b + c for a, b, c in zip(direct, parents, nested)] * 2)
    return rows


def verify(raw):
    rows = list(ROW.iter_unpack(raw))
    expected = oracle()
    if len(rows) != len(expected):
        raise ValueError(f"received {len(rows)} rows, expected {len(expected)}")
    for lane, (got, want) in enumerate(zip(rows, expected)):
        if got != want:
            field = next(i for i, pair in enumerate(zip(got, want)) if pair[0] != pair[1])
            raise ValueError(f"row {lane} field {field}: {got[field]} != {want[field]}")
    return len(rows)


def reject_wrong_rank(raw):
    try:
        verify(raw)
    except ValueError as exc:
        if str(exc) != "row 128 field 10: 2 != 0":
            raise
    else:
        raise ValueError("the bad nested rank passed")


def main(exe):
    capture = Path(__file__).with_name("multiwarp-gb10.bin").read_bytes()
    if hashlib.sha256(capture).hexdigest() != "9352efbef94a500d08dec7260328e3c10195627f3f2ede35049785287441d236":
        raise ValueError("GB10 capture digest mismatch")
    rows = verify(capture)

    damaged = bytearray(capture)
    struct.pack_into("<I", damaged, 128 * ROW.size + 10 * 4, 2)
    reject_wrong_rank(damaged)
    print("GB10 wrong-rank control caught at row 128, field 10")

    for order in MODES:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        result = subprocess.check_output([exe], env=env, timeout=30)
        verify(result)
        if result != capture:
            raise ValueError(f"{order}: CPU records differ from GB10")
        bad = subprocess.check_output([exe, "bad-rank"], env=env, timeout=30)
        reject_wrong_rank(bad)
        print(f"{order}: {rows:,} rows and all {len(capture):,} GB10 bytes matched, CPU rank fault rejected")

    invalid = {
        "dynamic64": "tiled_partition requires a power of two from 1 through 32",
        "ragged": "multi-warp tile requires a larger parent evenly divisible by tile width",
        "equal": "multi-warp tile requires a larger parent evenly divisible by tile width",
    }
    invalid["shfl"] = "multi-warp tile shuffle source is outside the tile"
    for case, message in invalid.items():
        result = subprocess.run([exe, case], capture_output=True, timeout=10)
        if result.returncode >= 0 or message.encode() not in result.stderr:
            raise ValueError(f"{case}: expected fail-closed diagnostic, got {result.stderr!r}")
        print(f"{case}: rejected with expected diagnostic")


if __name__ == "__main__":
    main(sys.argv[1])
