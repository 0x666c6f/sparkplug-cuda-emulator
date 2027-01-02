# SPDX-License-Identifier: Apache-2.0
"""Check exact store and update words, adjacent guards and a missed update."""
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<4I")
FIELDS = ("leading guard", "store", "update", "trailing guard")
ORDERS = ("ascending", "descending", "seeded:17")


def expected():
    return b"".join(ROW.pack(0x1234b000 + i, 528, 535, 0xabcd0000 + i) for i in range(4))


def compare(raw, want, *, report_mismatch=True):
    if len(raw) != len(want):
        raise ValueError(f"{len(raw)} bytes, expected {len(want)}")
    for block, (actual, expected_row) in enumerate(zip(ROW.iter_unpack(raw), ROW.iter_unpack(want))):
        for field, a, b in zip(FIELDS, actual, expected_row):
            if a != b:
                detail = f"block {block} {field}: {a} != {b}"
                if report_mismatch:
                    detail = (f"cg_async_reduce_gb10: {detail}\n"
                              f"GB10 mismatch: expected={b:#010x} observed={a:#010x}")
                raise ValueError(detail)


def main(executable, capture=None):
    golden = Path(__file__).with_name("expected.bin").read_bytes()
    compare(golden, expected())
    if capture is not None:
        hardware = Path(capture).read_bytes()
        compare(hardware, golden)
        golden = hardware
        print(f"GB10: all {len(golden)} bytes match the frozen oracle")
    first = list(ROW.unpack_from(golden))
    first[FIELDS.index("update")] = 7
    missed = ROW.pack(*first) + golden[ROW.size:]
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        compare(subprocess.check_output([executable], env=env, timeout=30), golden)
        faulty = subprocess.check_output([executable, "miss-update"], env=env, timeout=30)
        compare(faulty, missed)
        try:
            compare(faulty, golden, report_mismatch=False)
        except ValueError as exc:
            print(f"{order}: all {len(golden)} bytes matched; missed update rejected at {exc}")
        else:
            raise ValueError("the missed-update control passed")


if __name__ == "__main__":
    main(*sys.argv[1:])
