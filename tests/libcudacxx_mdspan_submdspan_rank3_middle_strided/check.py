"""Replay and installed-package verification for dynamic rank-3 layout_right sliced
on its middle axis (dim 1) with a nonunit-step strided_slice while retaining both
outer axes (dim 0 and dim 2, full_extent).

Compares against the GB10 hardware golden (69 uint32_t words, gate 1725), requires exact
47-word divergence on --wrong-axis, exact 56-word divergence on --wrong-offset, rejects
-DFAULT_WRONG_LAYOUT on --wrong-signatures, and verifies a relocated
find_package(cuda_emulator REQUIRED CONFIG) consumer with 0 source-tree header leaks
on --installed.
"""
import hashlib
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
GOLDEN = HERE / "golden.txt"
CHECK_CPP = HERE / "check.cpp"

K_BUF_LEN = 42
EXPECTED_WORDS = 69
EXPECTED_ELEM_OFFSETS = (
    3, 4, 5, 9, 10, 11, 15, 16, 17,
    24, 25, 26, 30, 31, 32, 36, 37, 38,
)
EXPECTED_META = (2, 3, 3, 21, 6, 1, 3, 3, 18) + EXPECTED_ELEM_OFFSETS
EXPECTED_MUTATED = set(EXPECTED_ELEM_OFFSETS)
EXPECTED_UNTOUCHED = 24
EXPECTED_WRONG_AXIS_DIFFS = [
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68,
]
EXPECTED_WRONG_OFFSET_DIFFS = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
    48, 49, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68,
]


def load_golden():
    words = []
    for line in GOLDEN.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        words.append(int(line, 16))
    if len(words) != EXPECTED_WORDS:
        sys.exit(f"golden.txt has {len(words)} words, expected {EXPECTED_WORDS}")
    raw = struct.pack(f"<{EXPECTED_WORDS}I", *words)
    return words, raw, hashlib.sha256(raw).hexdigest()


def run_binary(exe):
    p = subprocess.run([str(exe)], capture_output=True, check=True, timeout=60)
    if len(p.stdout) != 4 * EXPECTED_WORDS:
        sys.exit(f"FAIL: binary returned {len(p.stdout)} bytes, expected {4 * EXPECTED_WORDS}")
    return p.stdout, struct.unpack(f"<{EXPECTED_WORDS}I", p.stdout)


def diff_indices(a, b):
    return [i for i, (x, y) in enumerate(zip(a, b)) if x != y]


def check_nominal_words(exp_words, exp_raw, got_words, got_raw, label):
    if got_raw != exp_raw or got_words[K_BUF_LEN:] != EXPECTED_META:
        diffs = diff_indices(exp_words, got_words)
        sys.exit(f"FAIL {label}: {len(diffs)}/{EXPECTED_WORDS} words differ at {diffs}")
    untouched = sum(
        1 for i in range(K_BUF_LEN)
        if i not in EXPECTED_MUTATED and (got_words[i] & 0x00100000) == 0
    )
    if untouched != EXPECTED_UNTOUCHED:
        sys.exit(f"FAIL {label}: untouched backing words {untouched} != {EXPECTED_UNTOUCHED}")


def check_replay(exe):
    exp_words, exp_raw, exp_sha = load_golden()
    got_raw, got_words = run_binary(exe)
    check_nominal_words(exp_words, exp_raw, got_words, got_raw, "replay")
    print(
        f"PASS replay: {EXPECTED_WORDS}/{EXPECTED_WORDS} words exact, "
        f"{EXPECTED_UNTOUCHED}/{K_BUF_LEN} untouched, extents=[2,3,3] strides=[21,6,1] off=3, sha256={exp_sha[:16]}"
    )


def check_wrong_axis(exe):
    exp_words, _, _ = load_golden()
    _, got_words = run_binary(exe)
    diffs = diff_indices(exp_words, got_words)
    if diffs != EXPECTED_WRONG_AXIS_DIFFS:
        sys.exit(f"FAIL wrong-axis: diffs {diffs} != {EXPECTED_WRONG_AXIS_DIFFS}")
    print(f"PASS wrong-axis control: {len(diffs)}/{EXPECTED_WORDS} exact word differences detected")


def check_wrong_offset(exe):
    exp_words, _, _ = load_golden()
    _, got_words = run_binary(exe)
    diffs = diff_indices(exp_words, got_words)
    if diffs != EXPECTED_WRONG_OFFSET_DIFFS:
        sys.exit(f"FAIL wrong-offset: diffs {diffs} != {EXPECTED_WRONG_OFFSET_DIFFS}")
    print(f"PASS wrong-offset control: {len(diffs)}/{EXPECTED_WORDS} exact word differences detected")


def check_wrong_signatures(cxx, cccl):
    p = subprocess.run(
        [
            cxx, "-std=c++20", "-fsyntax-only",
            "-I", str(REPO / "emu"), "-I", str(REPO / "emu/include"),
            "-isystem", str(cccl),
            "-DCCCL_DISABLE_FP16_SUPPORT", "-DCUDA_EMU_ENABLE_VECTORS",
            "-DFAULT_WRONG_LAYOUT",
            str(CHECK_CPP),
        ],
        capture_output=True, text=True, timeout=60,
    )
    if p.returncode == 0:
        sys.exit("FAIL wrong-signatures: -DFAULT_WRONG_LAYOUT unexpectedly compiled")
    print("PASS wrong-signatures: -DFAULT_WRONG_LAYOUT rejected")


def check_installed(build_dir, cccl, cxx):
    exp_words, exp_raw, exp_sha = load_golden()
    repo_str = str(REPO.resolve())
    with tempfile.TemporaryDirectory(prefix="lcx-submd-r3mid-inst-") as td:
        tmp = pathlib.Path(td)
        prefix = tmp / "install"
        subprocess.run(
            ["cmake", "--install", str(build_dir), "--prefix", str(prefix)],
            check=True, stdout=subprocess.DEVNULL,
        )
        inc = prefix / "include" / "cuda-emulator"

        def build_and_run(label, extra_defs):
            src = tmp / f"src_{label}"
            bld = tmp / f"bld_{label}"
            src.mkdir()
            shutil.copy2(CHECK_CPP, src / "check.cpp")
            defs = " ".join(["CCCL_DISABLE_FP16_SUPPORT", "CUDA_EMU_ENABLE_VECTORS", *extra_defs])
            (src / "CMakeLists.txt").write_text(
                f"cmake_minimum_required(VERSION 3.16)\n"
                f"project(submdspan_r3mid_inst LANGUAGES CXX)\n"
                f"set(CMAKE_CXX_STANDARD 20)\n"
                f"find_package(cuda_emulator REQUIRED CONFIG)\n"
                f"add_executable(app check.cpp)\n"
                f"target_link_libraries(app PRIVATE cuda_emulator::cuda_emulator)\n"
                f"set_target_properties(app PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)\n"
                f"target_include_directories(app SYSTEM PRIVATE \"{cccl}\")\n"
                f"target_compile_definitions(app PRIVATE {defs})\n"
            )
            subprocess.run(
                ["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_CXX_COMPILER={cxx}", f"-DCMAKE_PREFIX_PATH={prefix}"],
                check=True, stdout=subprocess.DEVNULL,
            )
            subprocess.run(["cmake", "--build", str(bld)], check=True, stdout=subprocess.DEVNULL)
            return run_binary(bld / "app")

        got_raw, got_words = build_and_run("ok", [])
        check_nominal_words(exp_words, exp_raw, got_words, got_raw, "installed")

        _, wa_words = build_and_run("wrong_axis", ["FAULT_WRONG_AXIS"])
        wa_diffs = diff_indices(exp_words, wa_words)
        if wa_diffs != EXPECTED_WRONG_AXIS_DIFFS:
            sys.exit(f"FAIL installed wrong-axis: diffs {wa_diffs} != {EXPECTED_WRONG_AXIS_DIFFS}")

        _, wo_words = build_and_run("wrong_offset", ["FAULT_WRONG_OFFSET"])
        wo_diffs = diff_indices(exp_words, wo_words)
        if wo_diffs != EXPECTED_WRONG_OFFSET_DIFFS:
            sys.exit(f"FAIL installed wrong-offset: diffs {wo_diffs} != {EXPECTED_WRONG_OFFSET_DIFFS}")

        p_hdr = subprocess.run(
            [
                cxx, "-std=c++20", "-fsyntax-only", "-H",
                "-I", str(inc), "-I", str(inc / "include"), "-isystem", str(cccl),
                "-DCCCL_DISABLE_FP16_SUPPORT", "-DCUDA_EMU_ENABLE_VECTORS",
                str(CHECK_CPP),
            ],
            capture_output=True, text=True, check=True, timeout=60,
        )
        leaks = [l for l in p_hdr.stderr.splitlines() if repo_str in l]
        if leaks:
            sys.exit(f"FAIL installed header leak: {leaks[0]}")

        p_sig = subprocess.run(
            [
                cxx, "-std=c++20", "-fsyntax-only",
                "-I", str(inc), "-I", str(inc / "include"), "-isystem", str(cccl),
                "-DCCCL_DISABLE_FP16_SUPPORT", "-DCUDA_EMU_ENABLE_VECTORS",
                "-DFAULT_WRONG_LAYOUT", str(CHECK_CPP),
            ],
            capture_output=True, text=True, timeout=60,
        )
        if p_sig.returncode == 0:
            sys.exit("FAIL installed wrong-layout control unexpectedly compiled")

    print(
        f"PASS installed: {EXPECTED_WORDS}/{EXPECTED_WORDS} words exact, "
        f"{len(EXPECTED_WRONG_AXIS_DIFFS)} wrong-axis / {len(EXPECTED_WRONG_OFFSET_DIFFS)} wrong-offset diffs, "
        f"0 source-tree leaks, sha256={exp_sha[:16]}"
    )


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: check.py [EXE | --wrong-axis EXE | --wrong-offset EXE | --wrong-signatures CXX CCCL | --installed BUILD_DIR CCCL CXX]")
    if sys.argv[1] == "--wrong-axis":
        check_wrong_axis(sys.argv[2])
    elif sys.argv[1] == "--wrong-offset":
        check_wrong_offset(sys.argv[2])
    elif sys.argv[1] == "--wrong-signatures":
        check_wrong_signatures(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "--installed":
        check_installed(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        check_replay(sys.argv[1])


if __name__ == "__main__":
    main()
