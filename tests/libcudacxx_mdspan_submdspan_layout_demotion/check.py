"""Replay and installed-package verification for layout-preserving vs layout-demoting cuda::std::submdspan.

Compares against the GB10 hardware golden (34 uint32_t words), requires exact 7-word
divergence on --wrong-axis, rejects -DFAULT_WRONG_LAYOUT on --wrong-signatures, and
verifies a relocated find_package(cuda_emulator REQUIRED CONFIG) consumer with 0
source-tree header leaks on --installed.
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

EXPECTED_WORDS = 34
EXPECTED_WRONG_AXIS_DIFFS = 7
EXPECTED_META = (3, 1, 4, 1, 3, 1, 3, 1, 3, 4)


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


def check_replay(exe):
    exp_words, exp_raw, exp_sha = load_golden()
    got_raw, got_words = run_binary(exe)
    if got_raw != exp_raw or got_words[24:] != EXPECTED_META:
        diffs = sum(1 for a, b in zip(exp_words, got_words) if a != b)
        sys.exit(f"FAIL replay: {diffs}/{EXPECTED_WORDS} words differ from GB10 golden ({exp_sha[:16]})")
    print(f"PASS replay: {EXPECTED_WORDS}/{EXPECTED_WORDS} words exact (offsets 3/1/4, strides [1,3]/[1,3]/[1]), sha256={exp_sha[:16]}")


def check_wrong_axis(exe):
    exp_words, _, _ = load_golden()
    _, got_words = run_binary(exe)
    diffs = sum(1 for a, b in zip(exp_words, got_words) if a != b)
    if diffs != EXPECTED_WRONG_AXIS_DIFFS:
        sys.exit(f"FAIL wrong-axis: got {diffs} diffs, expected {EXPECTED_WRONG_AXIS_DIFFS}")
    print(f"PASS wrong-axis control: {diffs}/{EXPECTED_WORDS} word differences detected")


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
    with tempfile.TemporaryDirectory(prefix="lcx-submd-demote-inst-") as td:
        tmp = pathlib.Path(td)
        prefix = tmp / "install"
        subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(prefix)], check=True, stdout=subprocess.DEVNULL)
        inc = prefix / "include" / "cuda-emulator"

        def build_and_run(label, extra_defs):
            src = tmp / f"src_{label}"
            bld = tmp / f"bld_{label}"
            src.mkdir()
            shutil.copy2(CHECK_CPP, src / "check.cpp")
            defs = " ".join(["CCCL_DISABLE_FP16_SUPPORT", "CUDA_EMU_ENABLE_VECTORS", *extra_defs])
            (src / "CMakeLists.txt").write_text(
                f"cmake_minimum_required(VERSION 3.16)\n"
                f"project(submdspan_demote_inst LANGUAGES CXX)\n"
                f"set(CMAKE_CXX_STANDARD 20)\n"
                f"find_package(cuda_emulator REQUIRED CONFIG)\n"
                f"add_executable(app check.cpp)\n"
                f"target_link_libraries(app PRIVATE cuda_emulator::cuda_emulator)\n"
                f"set_target_properties(app PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)\n"
                f"target_include_directories(app SYSTEM PRIVATE \"{cccl}\")\n"
                f"target_compile_definitions(app PRIVATE {defs})\n"
            )
            subprocess.run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_CXX_COMPILER={cxx}", f"-DCMAKE_PREFIX_PATH={prefix}"], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["cmake", "--build", str(bld)], check=True, stdout=subprocess.DEVNULL)
            return run_binary(bld / "app")

        got_raw, got_words = build_and_run("ok", [])
        if got_raw != exp_raw or got_words[24:] != EXPECTED_META:
            sys.exit("FAIL installed nominal mismatch")

        _, bad_words = build_and_run("wrong_axis", ["FAULT_WRONG_AXIS"])
        diffs = sum(1 for a, b in zip(exp_words, bad_words) if a != b)
        if diffs != EXPECTED_WRONG_AXIS_DIFFS:
            sys.exit(f"FAIL installed wrong-axis: got {diffs} diffs, expected {EXPECTED_WRONG_AXIS_DIFFS}")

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

    print(f"PASS installed: {EXPECTED_WORDS}/{EXPECTED_WORDS} words exact, {EXPECTED_WRONG_AXIS_DIFFS} wrong-axis diffs, 0 source-tree leaks, sha256={exp_sha[:16]}")


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: check.py [EXE | --wrong-axis EXE | --wrong-signatures CXX CCCL | --installed BUILD_DIR CCCL CXX]")
    if sys.argv[1] == "--wrong-axis":
        check_wrong_axis(sys.argv[2])
    elif sys.argv[1] == "--wrong-signatures":
        check_wrong_signatures(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "--installed":
        check_installed(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        check_replay(sys.argv[1])


if __name__ == "__main__":
    main()
