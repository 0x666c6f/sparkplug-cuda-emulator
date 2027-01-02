# SPDX-License-Identifier: Apache-2.0
"""Compile unchanged C and C++ consumers and replay the toolkit's host ABI."""
import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def compile_probe(compiler, language, headers, binary, overlay=None):
    standard = "c11" if language == "c" else "c++17"
    include = ["-I", overlay] if overlay is not None else []
    return subprocess.run(
        [compiler, "-x", language, f"-std={standard}", "-Wall", "-Wextra", "-Werror",
         *include, "-I", headers, HERE / "layout.c", "-o", binary],
        capture_output=True, text=True,
    )


def compare(expected, observed, language):
    if expected != observed:
        raise AssertionError("".join(difflib.unified_diff(
            expected.splitlines(True), observed.splitlines(True),
            fromfile="CUDA 13.5", tofile=language)))


def main(compiler, headers):
    expected = (HERE / "cuda-13.5-lp64.txt").read_text()
    original = (headers / "cuda.h").read_text()
    member = "    CUDA_KERNEL_NODE_PARAMS_v3 kernel;"
    assert original.count(member) == 1
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        binary = work / "layout"
        for language in ("c", "c++"):
            result = compile_probe(compiler, language, headers, binary)
            if result.returncode:
                raise RuntimeError(result.stderr)
            compare(expected, subprocess.check_output([binary], text=True, timeout=10), language)

        wrong_type = "typedef struct { CUDA_KERNEL_NODE_PARAMS_v3 layout; } WrongKernelParams;\n"
        mutated_header = work / "cuda.h"
        mutated_header.write_text(original.replace("typedef struct CUgraphNodeParams_st {",
            wrong_type + "typedef struct CUgraphNodeParams_st {", 1).replace(
                member, "    WrongKernelParams kernel;", 1))
        result = compile_probe(compiler, "c", headers, binary, work)
        assert result.returncode and "kernel member type" in result.stderr, result.stderr

        fields = "  unsigned int gridDimY;\n  unsigned int gridDimZ;"
        reversed_fields = "  unsigned int gridDimZ;\n  unsigned int gridDimY;"
        assert fields in original
        mutated_header.write_text(original.replace(fields, reversed_fields, 1))
        result = compile_probe(compiler, "c", headers, binary, work)
        if result.returncode:
            raise RuntimeError(result.stderr)
        observed = subprocess.check_output([binary], text=True, timeout=10)
        assert expected != observed, "same-size field reorder went undetected"
        print(f"C11 and C++17 match {len(expected.splitlines())} toolkit ABI rows; two mutations rejected")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
