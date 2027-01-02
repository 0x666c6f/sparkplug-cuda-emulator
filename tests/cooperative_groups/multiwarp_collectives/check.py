# SPDX-License-Identifier: Apache-2.0
"""Check sync, shfl, any and all of 64- to 512-thread tiles against an independent oracle and a GB10 capture.

    python3 -IB check.py EXECUTABLE GB10_BIN GB10_CONTROL_SHA256"""
import hashlib, os, struct, subprocess, sys
from pathlib import Path

BLOCKS, THREADS, WORDS = 2, 1024, 10
WIDTHS = (64, 128, 256, 512)
ORDERS = ("ascending", "descending", "seeded:17")
FIELDS = ("rank and meta", "shfl u64 low", "shfl u64 high", "shfl int", "any", "all",
          "read after sync", "read after second sync", "erased shfl low", "erased shfl high")
M32, M64 = 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF


def wide(b, t, w):
    return ((b + 1) << 56 ^ w << 40 ^ (t * 0x9E3779B97F4A7C15) & M64) & M64


def oracle(control=False):
    words = []
    for b in range(BLOCKS):
        for log, w in enumerate(WIDTHS):
            for t in range(THREADS):
                r, lane, base = t // w, t % w, t // w * w
                src = (r * 37 + 5 + control) % w
                s1 = wide(b, base + src, w)
                s2 = ((base + (r * 11 + w // 2 + 3) % w) * 2654435761 ^ b << 28 ^ w) & M32
                hit = r % 3 != 1 or control  # one lane raises the predicate of any
                miss = r % 2 == 0  # one lane drops the predicate of all
                first = base + (w - 1 - lane)
                second = base + (lane + w // 2) % w
                s3 = wide(b, base + (src + 5) % w, w) ^ 0x5555
                words += [lane | r << 12 | (THREADS // w) << 24, s1 & M32, s1 >> 32, s2, int(hit), int(not miss),
                          0x80000000 | b << 30 | log << 24 | first, 0x20000000 | b << 30 | log << 24 | (second ^ 0x2AA),
                          s3 & M32, s3 >> 32]
    return struct.pack(f"<{len(words)}I", *words)


def compare(raw, want, what):
    if len(raw) != len(want):
        raise ValueError(f"{what}: {len(raw)} bytes, expected {len(want)}")
    if raw == want:
        return
    for i in range(0, len(raw), 4):
        if raw[i:i + 4] != want[i:i + 4]:
            row, field = divmod(i // 4, WORDS)
            b, rest = divmod(row, len(WIDTHS) * THREADS)
            log, t = divmod(rest, THREADS)
            got, exp = struct.unpack_from("<I", raw, i)[0], struct.unpack_from("<I", want, i)[0]
            raise ValueError(f"{what}: block {b} width {WIDTHS[log]} thread {t} {FIELDS[field]}: {got:#x} != {exp:#x}")


def main(exe, capture, control_digest):
    want, control = oracle(), oracle(True)
    gb10 = Path(capture).read_bytes()
    compare(gb10, want, "GB10")
    digest = Path(control_digest).read_text().split()[0]
    if hashlib.sha256(control).hexdigest() != digest:
        raise ValueError("the oracle of the control is not the GB10 control capture")
    compare(control, control, "control")
    try:
        compare(control, want, "control")
    except ValueError as exc:
        print(f"GB10: {len(gb10):,} bytes equal the oracle; the control capture differs from it ({exc})")
    else:
        raise ValueError("the control equals the normal run")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        compare(subprocess.check_output([exe], env=env, timeout=60), gb10, order)
        compare(subprocess.check_output([exe, "control"], env=env, timeout=60), control, f"{order} control")
        stale = subprocess.check_output([exe, "skip-sync"], env=env, timeout=60)
        try:
            compare(stale, gb10, f"{order} skip-sync")
        except ValueError as exc:
            print(f"{order}: GB10 bytes and the control matched; a sync made __syncwarp rejected ({exc})")
        else:
            raise ValueError(f"{order}: a missing tile sync went unnoticed")


if __name__ == "__main__":
    main(*sys.argv[1:])
