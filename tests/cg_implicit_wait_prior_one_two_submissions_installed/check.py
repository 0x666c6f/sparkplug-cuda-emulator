# SPDX-License-Identifier: Apache-2.0
"""Replay the two observations from GB10 gate 4854."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys


def window(fill, payload):
    data = bytearray(range(fill, fill + 64))
    data[16:32] = bytes(range(payload, payload + 16))
    return bytes(data)


def compare(actual, reference):
    if len(actual) != len(reference):
        raise ValueError(f"{len(actual)} bytes, expected {len(reference)}")
    for offset, (got, want) in enumerate(zip(actual, reference, strict=True)):
        if got != want:
            raise ValueError(f"offset {offset}: expected {want:02x}, got {got:02x}")


def main(executable):
    here = Path(__file__).parent
    nominal = (here / "nominal.bin").read_bytes()
    if sha256(nominal).hexdigest() != "b42fa75d3376f0fa5b1164e6ba9fdc8640c6fad54c6640c367327a49ca38a160":
        raise ValueError("unexpected gate 4854 capture digest")
    compare((here / "repeat.bin").read_bytes(), nominal)
    compare(nominal, window(0xC0, 0x40) + window(0x80, 0x60))

    actual = subprocess.check_output([executable], timeout=20)
    compare(actual, nominal)
    stale = bytearray(actual)
    stale[16:32] = bytes(range(0xD0, 0xE0))
    differences = [i for i, (got, want) in enumerate(zip(stale, nominal, strict=True)) if got != want]
    if differences != list(range(16, 32)):
        raise ValueError(f"stale-first control changed unexpected offsets: {differences}")
    try:
        compare(stale, nominal)
    except ValueError as exc:
        if str(exc) != "offset 16: expected 40, got d0":
            raise
        print(f"Stale first payload rejected, {exc}")
    else:
        raise ValueError("stale first payload unexpectedly matched GB10")

    compare(subprocess.check_output([executable], timeout=20), nominal)
    print("Both gate 4854 checkpoints match, 64 bytes and 48 guards per window")
    print("Fresh nominal matches all 128 bytes after the stale control")


if __name__ == "__main__":
    main(sys.argv[1])
