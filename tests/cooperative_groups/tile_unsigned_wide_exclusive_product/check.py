# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 product scans and verify wrong-boundary and wrong-identity controls."""
import argparse
from hashlib import sha256
from math import prod
from pathlib import Path
from struct import Struct
from subprocess import check_output

ROW = Struct("<IIIIQ")
OPERANDS = (0x100000001, 0x100000003, 7, 19, 5, 11, 13, 17)
MASK = (1 << 64) - 1


def expected(joined):
    rows = []
    for lane in range(32):
        if lane < len(OPERANDS):
            first = 0 if joined else lane - lane % 4
            prefix = prod(OPERANDS[first:lane]) & MASK if lane > first else 0
            rank, size = lane % 4, 4
        else:
            rank = size = 0xFFFFFFFF
            prefix = 0xD4A0000020000000 + lane
        rows.append(ROW.pack(0x527A0000 + lane, 0xB10C0000 + lane, rank, size, prefix))
    return b"".join(rows)


def require(actual, reference):
    if actual != reference:
        raise ValueError(f"expected {sha256(reference).hexdigest()}, observed {sha256(actual).hexdigest()}")


def require_rejection(actual, reference, description):
    try:
        require(actual, reference)
    except ValueError as mismatch:
        print(f"{description}: {mismatch}")
        return
    raise AssertionError(f"accepted {description}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    baseline = check_output([args.executable.resolve()], timeout=30)
    control = check_output([args.executable.resolve(), "cross-tile-control"], timeout=30)
    for data, joined, name in ((baseline, False, "gb10.bin"), (control, True, "gb10-cross-tile-control.bin")):
        require(data, expected(joined))
        require(data, (Path(__file__).parent / name).read_bytes())
        print(f"{name}: {len(data)} bytes, SHA-256 {sha256(data).hexdigest()}")
    changed = [
        lane for lane, (correct, wrong) in enumerate(zip(ROW.iter_unpack(baseline), ROW.iter_unpack(control), strict=True))
        if correct != wrong
    ]
    if changed != [4, 5, 6, 7]:
        raise ValueError(f"wrong cross-tile lane set: {changed}")
    require_rejection(control, baseline, "joined-tile output as the baseline")
    for lane in changed:
        row = slice(lane * ROW.size, (lane + 1) * ROW.size)
        if baseline[row][:16] != control[row][:16]:
            raise ValueError(f"control changed a guard or tile field at lane {lane}")
        wrong = bytearray(baseline)
        wrong[row] = control[row]
        require_rejection(wrong, baseline, f"joined-tile prefix at lane {lane}")
    for lane in (0, 4):
        wrong = bytearray(baseline)
        wrong[lane * ROW.size + 16] = 1
        require_rejection(wrong, baseline, f"one as the rank-zero result at lane {lane}")
    print("64 guard words and 24 inactive rows intact. Cross-tile control changes lanes 4–7. Rank-zero one rejected at lanes 0 and 4.")


if __name__ == "__main__":
    main()
