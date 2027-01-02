#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""libcu++ of CCCL 13.5, unchanged, on the __x word of __half and __nv_bfloat16.

usage: check.py CXX EMU_DIR LIBCUDACXX

The CCCL folder is an argument, so the test cannot pass without it. probe.cpp is compiled with the emulator's headers
as CUDA's plain structs and as CUDA's classes, and each line it prints must equal the line computed here from IEEE 754.
Then three kinds of copies of the headers must each be told apart from the real ones:
  spelling:       the word under another name, same layout: the compiler stops in CCCL's storage.h on __x
                  (for __half alone, for __nv_bfloat16 alone, and for both classes).
  representation: __x one byte in the same two-byte union, same size, alignment and offset: compiles, and the lines differ.
  layout:         __x a second member after code instead of the same bytes: a layout static_assert of probe.cpp stops it.
"""
import math
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
PROBE = HERE / "probe.cpp"
MODES = {"plain": [], "classes": ["-DCUDA_EMU_ENABLE_HALF_CLASSES"]}

HALF = [0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF,
        0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01, 0x7D55, 0x7FFF, 0xFFFF]
BF16 = [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x3F80, 0xBF80, 0x7F7F,
        0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0x7FAA, 0x7FFF, 0xFFFF]


def encode(value, exp_bits, man_bits):
    """An exact power of two or finite value representable in the format, as its word."""
    bias = (1 << (exp_bits - 1)) - 1
    sign = 0x8000 if math.copysign(1.0, value) < 0 else 0
    value = abs(value)
    m, e = math.frexp(value)  # value = m * 2**e, 0.5 <= m < 1
    exp = e - 1 + bias
    assert 0 < exp < (1 << exp_bits) - 1
    frac = (m * 2 - 1) * (1 << man_bits)
    assert frac == int(frac)
    return sign | (exp << man_bits) | int(frac)


def expected(name, words, exp_bits, man_bits, snan):
    exp_mask = ((1 << exp_bits) - 1) << man_bits
    man_mask = (1 << man_bits) - 1
    lines = []
    for w in words:
        e, m = w & exp_mask, w & man_mask
        nan = e == exp_mask and m != 0
        inf = e == exp_mask and m == 0
        finite = e != exp_mask
        normal = e not in (0, exp_mask)
        cls = "nan" if nan else "infinite" if inf else "normal" if normal else "subnormal" if m else "zero"
        lines.append(f"{name} {w:04x} storage={w:04x} signbit={w >> 15} isnan={int(nan)} isinf={int(inf)} "
                     f"isfinite={int(finite)} isnormal={int(normal)} class={cls} "
                     f"copysign+={w & 0x7FFF:04x} copysign-={w | 0x8000:04x}")
    max_finite = ((exp_mask - (1 << man_bits)) | man_mask)
    # A signaling NaN has the quiet bit (the top bit of the fraction) clear; CCCL 13.5 returns this word for it.
    assert (snan & exp_mask) == exp_mask and snan & man_mask and not snan & (1 << (man_bits - 1))
    lines.append(f"{name} limits infinity={exp_mask:04x} quiet_NaN={exp_mask | 1 << (man_bits - 1):04x} "
                 f"signaling_NaN={snan:04x} min={1 << man_bits:04x} denorm_min=0001 max={max_finite:04x} "
                 f"lowest={0x8000 | max_finite:04x} epsilon={encode(2.0 ** -man_bits, exp_bits, man_bits):04x} "
                 f"round_error={encode(0.5, exp_bits, man_bits):04x}")
    return lines


EXPECTED = expected("half", HALF, 5, 10, 0x7D00) + expected("bf16", BF16, 8, 7, 0x7FA0)


def compile_probe(cxx, emu, cccl, mode, out, syntax_only=False):
    cmd = [cxx, "-std=c++20", "-I", str(emu), "-I", str(emu / "include"), "-isystem", str(cccl),
           *MODES[mode], "-DCCCL_DISABLE_NVFP8_SUPPORT", str(PROBE)]
    cmd += ["-fsyntax-only"] if syntax_only else ["-o", str(out)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300)


def run_probe(cxx, emu, cccl, mode, tmp, tag):
    exe = tmp / f"probe-{tag}-{mode}"
    p = compile_probe(cxx, emu, cccl, mode, exe)
    if p.returncode:
        return None, p.stderr
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    if r.returncode:
        return None, f"probe exited {r.returncode}\n{r.stderr}"
    return r.stdout.splitlines(), ""


def first_difference(lines):
    for i, (want, got) in enumerate(zip(EXPECTED, lines)):
        if want != got:
            return f"line {i + 1}: expected '{want}' observed '{got}'"
    if len(lines) != len(EXPECTED):
        return f"{len(lines)} lines, expected {len(EXPECTED)}"
    return None


def mutated(emu, tmp, tag, edits):
    """A copy of the headers with each (file, pattern, replacement, count) applied; each must match exactly count times."""
    root = tmp / f"emu-{tag}"
    shutil.copytree(emu, root)
    for rel, pattern, repl, count in edits:
        path = root / rel
        text, n = re.subn(pattern, repl, path.read_text())
        if n != count:
            sys.exit(f"FAIL control {tag}: {pattern!r} matched {n} times in {rel}, expected {count}")
        path.write_text(text)
    return root


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    cxx, emu, cccl = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    storage_h = cccl / "cuda/std/__floating_point/storage.h"
    if not storage_h.is_file() or "using _Tp::__x;" not in storage_h.read_text():
        sys.exit(f"FAIL {storage_h} is missing or no longer says 'using _Tp::__x;'")

    with tempfile.TemporaryDirectory(prefix="half-member-name-cccl-") as td:
        tmp = pathlib.Path(td)
        for mode in MODES:
            lines, err = run_probe(cxx, emu, cccl, mode, tmp, "real")
            if lines is None:
                sys.exit(f"FAIL {mode}: probe did not build or run\n{err[:4000]}")
            diff = first_difference(lines)
            if diff:
                sys.exit(f"FAIL {mode}: {diff}")
        print(f"half_member_name_cccl: plain and classes: {len(EXPECTED)} lines each equal IEEE 754")

        word = r"\b__x\b"
        spelling = [
            ("half", "plain", [("include/cuda_fp16.h", word, "__emu_word", 2)], ("__half",)),
            ("bf16", "plain", [("include/cuda_bf16.h", word, "__emu_word", 1)], ("__nv_bfloat16",)),
            ("classes", "classes", [("fp16_class.h", word, "__emu_word", 2)], ("__half", "__nv_bfloat16")),
        ]
        for tag, mode, edits, type_names in spelling:
            root = mutated(emu, tmp, f"spelling-{tag}", edits)
            p = compile_probe(cxx, root, cccl, mode, None, syntax_only=True)
            if p.returncode == 0:
                sys.exit(f"FAIL spelling control {tag}: the probe compiled without __x")
            for type_name in type_names:
                stop = re.compile(r"storage\.h:\d+:\d+: error: .__x. has not been declared in .struct " + re.escape(type_name) + r".")
                if not stop.search(p.stderr):
                    sys.exit(f"FAIL spelling control {tag}: did not stop in storage.h on __x of {type_name}\n{p.stderr[:4000]}")
            if "static assertion failed: CCCL storage layout" in p.stderr:
                sys.exit(f"FAIL spelling control {tag}: a layout check failed too, so the name alone is not shown\n{p.stderr[:4000]}")
            print(f"half_member_name_cccl: spelling control {tag} ({mode}) stops in storage.h on __x of {' and '.join(type_names)}")

        root = mutated(emu, tmp, "representation", [("fp16_class.h", r"uint16_t __x;", "uint8_t __x;", 1)])
        lines, err = run_probe(cxx, root, cccl, "classes", tmp, "representation")
        if lines is None:
            sys.exit(f"FAIL representation control: expected it to build and run\n{err[:4000]}")
        diff = first_difference(lines)
        if diff is None:
            sys.exit("FAIL representation control: a one-byte __x gave the same lines")
        print(f"half_member_name_cccl: representation control (classes, one-byte __x) differs: {diff}")

        root = mutated(emu, tmp, "layout", [(
            "include/cuda_fp16.h", r"union \{\n    uint16_t __x;\n    uint16_t code;\n  \};",
            "uint16_t code;\n  uint16_t __x;", 1)])
        p = compile_probe(cxx, root, cccl, "plain", None, syntax_only=True)
        if p.returncode == 0 or "static assertion failed: CCCL storage layout" not in p.stderr:
            sys.exit(f"FAIL layout control: a second member __x was not stopped by the layout checks\n{p.stderr[:4000]}")
        print("half_member_name_cccl: layout control (plain, __x after code) stops on CCCL storage layout")
    return 0


if __name__ == "__main__":
    sys.exit(main())
