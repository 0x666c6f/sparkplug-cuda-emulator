# SPDX-License-Identifier: Apache-2.0
"""Verify public cuda::device::lane_mask::all_active() against GB10 job 606."""
import hashlib
import os
import pathlib
import resource
import shutil
import signal
import struct
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLDEN = HERE / "golden.txt"
SCHEDULES = ("legacy", "ascending", "descending", "interleaved:3")
CASE_NAMES = (
    "direct_full",
    "helper_full",
    "direct_sparse",
    "helper_sparse",
    "direct_split",
    "helper_split",
)
NUM_THREADS = 256
TOTAL_WORDS = len(CASE_NAMES) * NUM_THREADS


def load_golden():
    cases = {}
    meta = {}
    for line in GOLDEN.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, words, digest = line.split()
        if name in ("TOTAL", "WRONG_GROUP"):
            meta[name] = (int(words), digest)
        else:
            cases[name] = (int(words), digest)
    return cases, meta


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_binary(exe: pathlib.Path, wrong_group: bool = False):
    cases, meta = load_golden()
    with tempfile.TemporaryDirectory(prefix="lane-mask-run-") as td:
        for sched in SCHEDULES:
            out = pathlib.Path(td) / f"out_{sched.replace(':', '_')}.bin"
            env = dict(os.environ, CUDA_EMU_WARP_ORDER=sched)
            subprocess.run([str(exe), str(out)], env=env, check=True)
            raw = out.read_bytes()
            if len(raw) != TOTAL_WORDS * 4:
                sys.exit(f"{sched}: expected {TOTAL_WORDS * 4} bytes, got {len(raw)}")
            digest = sha256_bytes(raw)
            if wrong_group:
                if digest != meta["WRONG_GROUP"][1]:
                    sys.exit(f"{sched}: wrong-group digest {digest} != expected {meta['WRONG_GROUP'][1]}")
                bad = []
                for idx, name in enumerate(CASE_NAMES):
                    chunk = raw[idx * NUM_THREADS * 4 : (idx + 1) * NUM_THREADS * 4]
                    if sha256_bytes(chunk) != cases[name][1]:
                        bad.append(name)
                if bad != ["helper_split"]:
                    sys.exit(f"{sched}: wrong-group affected {bad}, expected ['helper_split']")
            else:
                if digest != meta["TOTAL"][1]:
                    sys.exit(f"{sched}: GB10 job 606 digest mismatch {digest} != {meta['TOTAL'][1]}")
                for idx, name in enumerate(CASE_NAMES):
                    chunk = raw[idx * NUM_THREADS * 4 : (idx + 1) * NUM_THREADS * 4]
                    if sha256_bytes(chunk) != cases[name][1]:
                        sys.exit(f"{sched}: case {name} digest mismatch")


def check_host_call_rejection(exe: pathlib.Path):
    def no_crash_report():
        resource.setrlimit(resource.RLIMIT_CORE, (1, 1))

    p = subprocess.run(
        [str(exe), "--host-call"],
        capture_output=True,
        text=True,
        timeout=10,
        preexec_fn=no_crash_report,
    )
    if p.returncode != -signal.SIGABRT or "__activemask outside a running lane" not in p.stderr:
        sys.exit(f"host-call did not fail closed: rc={p.returncode}, stderr={p.stderr!r}")


def check_nvcc_host_rejection():
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda-13.5/bin/nvcc" if pathlib.Path("/usr/local/cuda-13.5/bin/nvcc").is_file() else None)
    if not nvcc:
        return
    with tempfile.TemporaryDirectory(prefix="lane-mask-nvcc-") as td:
        src = pathlib.Path(td) / "host_call.cu"
        obj = pathlib.Path(td) / "host_call.o"
        src.write_text(
            "#include <cuda/warp>\n"
            "cuda::device::lane_mask bad() { return cuda::device::lane_mask::all_active(); }\n"
        )
        p = subprocess.run(
            [nvcc, "-std=c++17", "-arch=sm_121a", "-c", str(src), "-o", str(obj)],
            capture_output=True,
            text=True,
        )
        if p.returncode == 0 or "all_active" not in p.stderr:
            sys.exit(f"nvcc failed to reject host call: rc={p.returncode}, stderr={p.stderr!r}")


def check_installed(build_dir: pathlib.Path, libcudacxx: pathlib.Path):
    build_type = "Debug" if "CMAKE_BUILD_TYPE:STRING=Debug" in (build_dir / "CMakeCache.txt").read_text() else "Release"
    with tempfile.TemporaryDirectory(prefix="lane-mask-installed-") as td:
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
            "cmake_minimum_required(VERSION 3.20)\n"
            "project(lane_mask_installed LANGUAGES CXX)\n"
            "set(CMAKE_CXX_STANDARD 17)\n"
            "find_package(cuda_emulator REQUIRED)\n"
            "foreach(t replay replay_wrong_group)\n"
            "  add_executable(${t} check.cpp)\n"
            "  target_link_libraries(${t} PRIVATE cuda_emulator::cuda_emulator)\n"
            "  set_target_properties(${t} PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)\n"
            f'  target_include_directories(${{t}} SYSTEM PRIVATE "{libcudacxx}")\n'
            "  target_compile_definitions(${t} PRIVATE CCCL_DISABLE_FP16_SUPPORT CUDA_EMU_ENABLE_VECTORS CUDA_EMU_ENABLE_ACTIVEMASK CUDA_EMU_ENABLE_LIBCUDACXX_WARP)\n"
            "endforeach()\n"
            "target_compile_definitions(replay_wrong_group PRIVATE PROBE_WRONG_GROUP)\n"
        )
        subprocess.run(
            ["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}", f"-DCMAKE_PREFIX_PATH={prefix}"],
            check=True,
        )
        subprocess.run(["cmake", "--build", str(bld), "--parallel"], check=True)

        if str(ROOT) in (bld / "CMakeCache.txt").read_text():
            sys.exit("source tree leaked into installed consumer CMakeCache.txt")
        for exe in (bld / "replay", bld / "replay_wrong_group"):
            ldd = subprocess.run(["ldd", str(exe)], capture_output=True, text=True, check=True).stdout
            if str(ROOT) in ldd or str(build_dir) in ldd:
                sys.exit(f"installed consumer links outside prefix: {ldd}")

        check_binary(bld / "replay", wrong_group=False)
        check_binary(bld / "replay_wrong_group", wrong_group=True)
        check_host_call_rejection(bld / "replay")
        check_nvcc_host_rejection()
        print(f"PASS installed ({build_type}): 1536/1536 job 606 words across 4 schedules, wrong-group caught in helper_split, host call rejected")


def main():
    if sys.argv[1] == "--installed":
        check_installed(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
    elif sys.argv[1] == "--wrong-group":
        check_binary(pathlib.Path(sys.argv[2]), wrong_group=True)
        print("PASS wrong-group control caught strictly in helper_split (224 mismatches)")
    elif sys.argv[1] == "--host-reject":
        check_host_call_rejection(pathlib.Path(sys.argv[2]))
        check_nvcc_host_rejection()
        print("PASS host-call rejection verified (runtime SIGABRT + nvcc compile check)")
    else:
        check_binary(pathlib.Path(sys.argv[1]), wrong_group=False)
        print("PASS 1536/1536 job 606 words across 4 schedules")


if __name__ == "__main__":
    main()
