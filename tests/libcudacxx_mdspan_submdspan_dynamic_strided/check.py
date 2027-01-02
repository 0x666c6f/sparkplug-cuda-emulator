"""Replay and installed-package verification for dynamic nonunit-step strided_slice
combined with a retained full_extent axis on cuda::std::dextents<size_t, 2> layout_right.

Compares against the GB10 hardware golden (62 uint32_t words, gate 1638), requires exact
28-word divergence on --wrong-step, exact 44-word divergence on --wrong-offset, rejects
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

K_BUF_LEN = 40
EXPECTED_WORDS = 62
EXPECTED_ELEM_OFFSETS = (5, 6, 7, 8, 9, 20, 21, 22, 23, 24, 35, 36, 37, 38, 39)
EXPECTED_META = (3, 5, 15, 1, 5, 5, 15) + EXPECTED_ELEM_OFFSETS
EXPECTED_MUTATED = set(EXPECTED_ELEM_OFFSETS)
EXPECTED_UNTOUCHED = 25
EXPECTED_WRONG_STEP_DIFFS = [
    15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    40, 42, 46, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
]
EXPECTED_WRONG_OFFSET_DIFFS = [
    5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    35, 36, 37, 38, 39, 40, 44, 45, 46, 47,
    48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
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
        f"{EXPECTED_UNTOUCHED}/{K_BUF_LEN} untouched, extents=[3,5] strides=[15,1] off=5, sha256={exp_sha[:16]}"
    )


def check_wrong_step(exe):
    exp_words, _, _ = load_golden()
    _, got_words = run_binary(exe)
    diffs = diff_indices(exp_words, got_words)
    if diffs != EXPECTED_WRONG_STEP_DIFFS:
        sys.exit(f"FAIL wrong-step: diffs {diffs} != {EXPECTED_WRONG_STEP_DIFFS}")
    print(f"PASS wrong-step control: {len(diffs)}/{EXPECTED_WORDS} exact word differences detected")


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
    with tempfile.TemporaryDirectory(prefix="lcx-submd-dynstrided-inst-") as td:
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
                f"project(submdspan_dynstrided_inst LANGUAGES CXX)\n"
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

        _, ws_words = build_and_run("wrong_step", ["FAULT_WRONG_STEP"])
        ws_diffs = diff_indices(exp_words, ws_words)
        if ws_diffs != EXPECTED_WRONG_STEP_DIFFS:
            sys.exit(f"FAIL installed wrong-step: diffs {ws_diffs} != {EXPECTED_WRONG_STEP_DIFFS}")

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
        f"{len(EXPECTED_WRONG_STEP_DIFFS)} wrong-step / {len(EXPECTED_WRONG_OFFSET_DIFFS)} wrong-offset diffs, "
        f"0 source-tree leaks, sha256={exp_sha[:16]}"
    )


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: check.py [EXE | --wrong-step EXE | --wrong-offset EXE | --wrong-signatures CXX CCCL | --installed BUILD_DIR CCCL CXX]")
    if sys.argv[1] == "--wrong-step":
        check_wrong_step(sys.argv[2])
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
