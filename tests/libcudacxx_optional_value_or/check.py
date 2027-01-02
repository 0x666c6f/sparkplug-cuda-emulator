# SPDX-License-Identifier: Apache-2.0
"""Verify CUDA 13.5 cuda::std::optional::value_or engaged-zero vs disengaged replay, controls, and relocated install."""
import hashlib
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLDEN = HERE / "golden.txt"
SCHEDULES = ("legacy", "ascending", "descending", "interleaved:3")
GROUPS = (
    "engaged_zero_vs_disengaged_scalar",
    "signed_zero_float_and_double",
    "struct_zero_transitions_and_const",
    "rvalue_move_only_and_zero_payload",
)
GROUP_BYTES = 8 * 8
TOTAL_BYTES = 32 * 8
WRONG_SIG_FLAGS = (
    "-DCUDA_EMU_OPTVOR_FAULT_NONCONVERTIBLE",
    "-DCUDA_EMU_OPTVOR_FAULT_LVALUE_MOVE_ONLY",
    "-DCUDA_EMU_OPTVOR_FAULT_RETURN_REF",
)


def load_golden():
    out = {}
    for line in GOLDEN.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, count, digest = line.split()
        out[name] = (int(count), digest)
    return out


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def check_binary(exe: pathlib.Path, inverted: bool = False):
    gold = load_golden()
    with tempfile.TemporaryDirectory(prefix="lcx-optvor-run-") as td:
        for sched in SCHEDULES:
            out = pathlib.Path(td) / f"out_{sched.replace(':', '_')}.bin"
            env = dict(os.environ, CUDA_EMU_WARP_ORDER=sched)
            subprocess.run([str(exe), str(out)], env=env, check=True)
            raw = out.read_bytes()
            if len(raw) != TOTAL_BYTES:
                sys.exit(f"{sched}: expected {TOTAL_BYTES} bytes, got {len(raw)}")
            total_sha = sha256_bytes(raw)
            group_shas = {
                name: sha256_bytes(raw[i * GROUP_BYTES : (i + 1) * GROUP_BYTES])
                for i, name in enumerate(GROUPS)
            }
            if inverted:
                if total_sha == gold["TOTAL"][1]:
                    sys.exit(f"{sched}: inverted-engagement control unexpectedly matched golden")
                if total_sha != gold["INVERTED"][1]:
                    sys.exit(f"{sched}: inverted-engagement digest {total_sha} != {gold['INVERTED'][1]}")
                changed = [g for g in GROUPS if group_shas[g] != gold[g][1]]
                if changed != ["engaged_zero_vs_disengaged_scalar"]:
                    sys.exit(
                        f"{sched}: inverted-engagement control affected {changed}, "
                        "expected ['engaged_zero_vs_disengaged_scalar']"
                    )
            else:
                if total_sha != gold["TOTAL"][1]:
                    sys.exit(f"{sched}: golden mismatch {total_sha} != {gold['TOTAL'][1]}")
                for g in GROUPS:
                    if group_shas[g] != gold[g][1]:
                        sys.exit(f"{sched}: group {g} mismatch")


def check_wrong_signatures(cxx: str, include_dirs: list[pathlib.Path], libcudacxx: pathlib.Path, check_no_leak: bool = False):
    base_cmd = [cxx, "-std=c++17", "-fsyntax-only"]
    for inc in include_dirs:
        base_cmd += ["-I", str(inc)]
    base_cmd += [
        "-isystem", str(libcudacxx.resolve()),
        "-DCCCL_DISABLE_FP16_SUPPORT",
        "-DCUDA_EMU_ENABLE_VECTORS",
    ]
    probe = HERE / "check.cpp"

    p_ok = subprocess.run(base_cmd + (["-H"] if check_no_leak else []) + [str(probe)], capture_output=True, text=True)
    if p_ok.returncode != 0:
        sys.exit(f"exact signature check failed:\n{p_ok.stderr}")
    if check_no_leak:
        root_str = str(ROOT.resolve())
        leaks = [l for l in p_ok.stderr.splitlines() if l.startswith(".") and root_str in l and str(HERE) not in l]
        if leaks:
            sys.exit("source-tree headers leaked into relocated compile:\n" + "\n".join(leaks[:5]))

    for flag in WRONG_SIG_FLAGS:
        p = subprocess.run(base_cmd + [flag, str(probe)], capture_output=True, text=True)
        if p.returncode == 0:
            sys.exit(f"compile control {flag} unexpectedly compiled")


def check_installed(build_dir: pathlib.Path, libcudacxx: pathlib.Path, cxx: str):
    cache = (build_dir / "CMakeCache.txt").read_text()
    build_type = "Debug" if "CMAKE_BUILD_TYPE:STRING=Debug" in cache else "Release"
    with tempfile.TemporaryDirectory(prefix="lcx-optvor-installed-") as td:
        tmp = pathlib.Path(td)
        prefix = tmp / "install"
        src = tmp / "consumer"
        bld = tmp / "consumer-build"
        src.mkdir()

        subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(prefix)], check=True)
        subprocess.run([sys.executable, str(ROOT / "tools" / "check_core.py"), "--package", str(prefix)], check=True)

        shutil.copy2(HERE / "cases.h", src / "cases.h")
        shutil.copy2(HERE / "check.cpp", src / "check.cpp")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(lcx_optvor_installed_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator REQUIRED CONFIG)\n"
            "foreach(tgt lcx_optvor_ok lcx_optvor_inverted)\n"
            "  add_executable(${tgt} check.cpp)\n"
            "  target_link_libraries(${tgt} PRIVATE cuda_emulator::cuda_emulator)\n"
            "  set_target_properties(${tgt} PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)\n"
            "  target_compile_definitions(${tgt} PRIVATE CCCL_DISABLE_FP16_SUPPORT CUDA_EMU_ENABLE_VECTORS)\n"
            f'  target_include_directories(${{tgt}} SYSTEM PRIVATE "{libcudacxx.resolve()}")\n'
            "endforeach()\n"
            "target_compile_definitions(lcx_optvor_inverted PRIVATE CUDA_EMU_OPTVOR_FAULT_INVERTED)\n"
        )
        subprocess.run(
            ["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}", f"-DCMAKE_PREFIX_PATH={prefix}"],
            check=True,
        )
        subprocess.run(["cmake", "--build", str(bld), "--parallel"], check=True)

        if str(ROOT) in (bld / "CMakeCache.txt").read_text():
            sys.exit("source tree leaked into installed consumer CMakeCache.txt")
        for exe in (bld / "lcx_optvor_ok", bld / "lcx_optvor_inverted"):
            ldd = subprocess.run(["ldd", str(exe)], capture_output=True, text=True, check=True).stdout
            if str(ROOT) in ldd or str(build_dir) in ldd:
                sys.exit(f"installed consumer links outside prefix: {ldd}")

        inc_root = prefix / "include" / "cuda-emulator"
        check_wrong_signatures(cxx, [src, inc_root, inc_root / "include"], libcudacxx, check_no_leak=True)
        check_binary(bld / "lcx_optvor_ok", inverted=False)
        check_binary(bld / "lcx_optvor_inverted", inverted=True)
        print(
            f"PASS installed ({build_type}): 32/32 cuda::std::optional::value_or cases exact across 4 schedules, "
            "inverted-engagement and 3/3 compile controls rejected, 0 source-tree leaks"
        )


def main():
    if sys.argv[1] == "--installed":
        check_installed(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == "--inverted":
        check_binary(pathlib.Path(sys.argv[2]), inverted=True)
        print("PASS inverted-engagement control rejected strictly in engaged_zero_vs_disengaged_scalar across 4 schedules")
    elif sys.argv[1] == "--wrong-signatures":
        check_wrong_signatures(sys.argv[2], [HERE, ROOT / "emu", ROOT / "emu" / "include"], pathlib.Path(sys.argv[3]))
        print("PASS cuda::std::optional::value_or signatures accepted and 3/3 compile controls rejected")
    else:
        check_binary(pathlib.Path(sys.argv[1]), inverted=False)
        print("PASS 32/32 cuda::std::optional::value_or cases exact across 4 schedules")


if __name__ == "__main__":
    main()
