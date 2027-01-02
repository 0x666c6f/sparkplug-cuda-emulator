# SPDX-License-Identifier: Apache-2.0
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIQ")
EXPECTED = (0x00000001FFFFFFFE, 0x8000000100000002, 0x0000000400000003, 0x0000000500000001)
SIGNED = (0x8000000000000011, 0x8000000100000002, 0x8000000000000000, 0x0000000500000001)
WORD_ONLY = {
    "upper-only": 0x0000000500000003,
    "lower-only": 0x0000000600000000,
}
ORDERS = ("ascending", "descending", "seeded:17")


def records(results):
    return b"".join(
        ROW.pack(0x527A0000 + i, 0xB10C0000 + i,
                 results[i // 32] if i % 32 < 4 else 0xD4A0000020000000 + i)
        for i in range(128)
    )


def require_nominal(actual, expected):
    if actual != expected:
        raise ValueError(f"expected {hashlib.sha256(expected).hexdigest()}, observed {hashlib.sha256(actual).hexdigest()}")


def main(executable):
    expected = records(EXPECTED)
    signed = records(SIGNED)
    for filename, reference in (("gb10.bin", expected), ("gb10-control.bin", signed)):
        if Path(__file__).with_name(filename).read_bytes() != reference:
            raise ValueError(f"{filename}: GB10 record mismatch")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "signed-order"], env=env, timeout=30)
        require_nominal(normal, expected)
        if control != signed:
            raise ValueError(f"{order}: signed-order result or guard mismatch")
        changed = [i for i, (a, b) in enumerate(zip(ROW.iter_unpack(normal), ROW.iter_unpack(control)))
                   if a != b]
        if changed != [0, 1, 2, 3, 64, 65, 66, 67]:
            raise ValueError(f"{order}: unexpected signed-order control differences {changed}")
        print(f"{order}: both {len(normal)}-byte records match; signed-order control alters eight active results")
        for mode, value in WORD_ONLY.items():
            faulty = subprocess.check_output([executable, mode], env=env, timeout=30)
            if faulty != records((*EXPECTED[:3], value)):
                raise ValueError(f"{order}: {mode} changed unexpected data")
            try:
                require_nominal(faulty, expected)
            except ValueError as exc:
                print(f"{order}: {mode} rejected at block 3 lanes 0-3, "
                      f"expected {EXPECTED[3]:#018x}, observed {value:#018x}; {exc}")
            else:
                raise AssertionError(f"{order}: {mode} passed as nominal minimum")


if __name__ == "__main__":
    main(sys.argv[1])
