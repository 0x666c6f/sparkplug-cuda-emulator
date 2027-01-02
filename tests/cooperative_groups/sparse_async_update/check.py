# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<3I")
FIELDS = ("before", "destination", "after")
ORDERS = ("ascending", "descending", "seeded:17")

# Group sums are 52, 33, 30 and 0. Seeds are 7 and 2**32-10.
EXPECTED = ((0x13570000, 92, 0xABCD0000), (0x13570001, 20, 0xABCD0001))
WRONG = ((0x13570000, 40, 0xABCD0000), (0x13570001, 72, 0xABCD0001))


def differences(raw, expected):
    if len(raw) != ROW.size * len(expected):
        raise ValueError(f"{len(raw)} bytes, expected {ROW.size * len(expected)}")
    return [
        (slot, field, actual, wanted)
        for slot, (row, want) in enumerate(zip(ROW.iter_unpack(raw), expected))
        for field, actual, wanted in zip(FIELDS, row, want)
        if actual != wanted
    ]


def main(executable, capture, control_capture):
    hardware = Path(capture).read_bytes()
    hardware_control = Path(control_capture).read_bytes()
    for name, raw, expected in (
        ("GB10", hardware, EXPECTED),
        ("GB10 control", hardware_control, WRONG),
    ):
        mismatch = differences(raw, expected)
        if mismatch:
            _, _, observed, wanted = mismatch[0]
            raise ValueError(
                f"cg_sparse_async_update_gb10: {name}: {mismatch}\n"
                f"GB10 mismatch: expected={wanted:#010x} observed={observed:#010x}"
            )
    print(f"GB10: both {len(hardware)}-byte captures match the frozen results")

    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        mismatch = differences(normal, EXPECTED)
        if mismatch or normal != hardware:
            detail = f"{order}: {mismatch}"
            if mismatch:
                _, _, observed, wanted = mismatch[0]
                detail = (f"cg_sparse_async_update_gb10: {detail}\n"
                          f"GB10 mismatch: expected={wanted:#010x} observed={observed:#010x}")
            raise ValueError(detail)
        control = subprocess.check_output([executable, "wrong-destination"], env=env, timeout=30)
        if control != hardware_control or differences(control, EXPECTED) != [
            (0, "destination", 40, 92), (1, "destination", 72, 20)
        ]:
            raise ValueError(f"{order}: wrong-destination control did not change exactly both destinations")
        print(f"{order}: all {len(normal)} bytes matched; both misdirected destination values detected")


if __name__ == "__main__":
    main(*sys.argv[1:])
