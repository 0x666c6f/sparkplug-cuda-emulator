# SPDX-License-Identifier: Apache-2.0
"""The records of hints.cu from PTX's rules alone, without the emulator: a load moves its bytes into each register,
sign-extending a signed element and zero-extending the others to the register's width; a store writes the low
bytes of each register and leaves the rest of its record as it was (0xa5)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate  # noqa: E402

WIDTH = {'h': 2, 'r': 4, 'l': 8, 'f': 4, 'd': 8, 'q': 16}
INPUT_BYTES = 8192


def input_bytes():
    z, m, out = 0x243f6a8885a308d3, (1 << 64) - 1, bytearray()
    for _ in range(INPUT_BYTES):
        z ^= (z << 13) & m
        z ^= z >> 7
        z ^= (z << 17) & m
        out.append((z >> 24) & 0xff)
    return bytes(out)


def records(spellings):
    data = input_bytes()
    R = generate.RECORD
    out = bytearray(b'\xa5' * (R * len(spellings)))
    for j, spelling in enumerate(spellings):
        n, letter, width = generate.shape(spelling)
        k = generate.kind(spelling, j)
        size, element, reg = n * width // 8, width // 8, WIDTH[k]
        offset = (j * 7 * size) % 4096 // size * size
        if spelling.startswith('ld.'):
            for q in range(n):
                raw = data[offset + q * element:offset + (q + 1) * element]
                value = int.from_bytes(raw, 'little')
                if letter == 's' and value >> (8 * element - 1):
                    value -= 1 << (8 * element)
                value &= (1 << (8 * reg)) - 1
                out[R * j + 8 * q:R * j + 8 * q + reg] = value.to_bytes(reg, 'little')
        else:
            for q in range(n):
                start = (offset + 16 * q) % 4064
                out[R * j + q * element:R * j + (q + 1) * element] = data[start:start + element]
    return bytes(out)
