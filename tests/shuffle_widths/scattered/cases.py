# SPDX-License-Identifier: Apache-2.0
"""python3 -IB cases.py FILE   the cases of tests/partial_shuffles with a scattered mask, and a width below 32, also with lanes that have ended, each with a wrong width that is defined too"""
import pathlib, struct, sys
WAYS = "index", "up", "down", "xor"; TYPES = "int;unsigned int;long;unsigned long;long long;unsigned long long;float;double;__half;__half2;__nv_bfloat16;__nv_bfloat162".split(";"); SIZES = [4, 4, 8, 8, 8, 8, 4, 8, 2, 4, 2, 4]


def scattered(mask): lanes = [i for i in range(32) if mask >> i & 1]; return lanes[-1] - lanes[0] + 1 != len(lanes)
def make():
    path = pathlib.Path(__file__).resolve().parents[2] / "partial_shuffles/check.py"; g = {"__name__": "cases", "__file__": str(path)}; exec(path.read_text(), g); source, out = g["source"], []
    for w, way in enumerate(WAYS):
        for _, mask, operand, _, value, ended, width in g["make"](way) + g["edges"](way):
            calls = [i for i in range(32) if mask[i] and not ended >> i & 1]
            if width == 32 or not any(scattered(mask[i]) for i in calls): continue
            reads = {n: [source(way, i, operand[i], n) for i in calls] for n in (1, 2, 4, 8, 16, 32)}; defined = [n for n in reads if all((mask[i] & ~ended) >> k & 1 for i, k in zip(calls, reads[n]))]
            assert width in defined
            other = max(defined, key=lambda n: (sum(a != b for a, b in zip(reads[n], reads[width])), n == width))
            out.append((w, width, other, mask, operand, value, dict(zip(calls, reads[width])), dict(zip(calls, reads[other])), ended))
    return out
def packed(cases): return b"".join(struct.pack("<32Q32I32I4I", *value, *mask, *operand, w, width, other, ended) for w, width, other, mask, operand, value, _, _, ended in cases)
def expected(cases, wrong=False):
    """8 bytes for each lane, case and type: the value of the lane that it reads, and 0xA5 where nobody writes"""
    return b"".join((struct.pack("<Q", c[5][reads[i]])[:size].ljust(8, b"\xA5") if i in reads else b"\xA5" * 8) for size in SIZES for c in cases for reads in (c[7 if wrong else 6],) for i in range(32))


if __name__ == "__main__": pathlib.Path(sys.argv[1]).write_bytes(packed(make()))
