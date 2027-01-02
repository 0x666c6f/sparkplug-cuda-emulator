# SPDX-License-Identifier: Apache-2.0
"""The records of weak.cu from PTX's rules alone, without the emulator: a load moves its bytes into each register,
sign-extending a signed element and zero-extending the others to the register's width, and the rest of its record
stays 0xa5; a store writes the low bytes of each register into a scratch of 0xa5, which is the first half of its
record (the second half stays 0xa5). Shared, local and constant memory hold the first 4,096 input bytes."""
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
    data, size = input_bytes(), generate.RECORD
    out = bytearray(b'\xa5' * (size * len(spellings)))
    for j, spelling in enumerate(spellings):
        n, letter, width = generate.shape(spelling)
        k = generate.kind(spelling, j)
        element, reg = width // 8, WIDTH[k]
        at = generate.offset(j, spelling)
        if spelling.startswith('ld.'):
            for q in range(n):
                value = int.from_bytes(data[at + q * element:at + (q + 1) * element], 'little')
                if letter == 's' and value >> (8 * element - 1):
                    value -= 1 << (8 * element)
                value &= (1 << (8 * reg)) - 1
                out[size * j + 8 * q:size * j + 8 * q + reg] = value.to_bytes(reg, 'little')
        else:
            for q in range(n):
                start = (at + 16 * q) % 4064
                out[size * j + q * element:size * j + (q + 1) * element] = data[start:start + element]
    return bytes(out)
