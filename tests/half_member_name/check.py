"""Relocated installed-package verification for half/__half and __nv_bfloat16 __x/code compatibility.

Verifies:
  1. Relocated find_package(cuda_emulator REQUIRED CONFIG) consumer in both plain and
     CUDA_EMU_ENABLE_HALF_CLASSES modes (zero source-tree header leaks).
  2. Exact storage aliasing, size, alignment, offset, and CCCL-style derived `using T::__x;`
     access without breaking the existing `code` spelling.
  3. Missing-member falsifier: dropping `__x` from each of fp16_class.h, cuda_fp16.h, and
     cuda_bf16.h in disposable header copies fails closed at compile time.
  4. CCCL 13.5 unchanged-source verification when CUDA_EMULATOR_LIBCUDACXX is set
     or a local CCCL header tree is present. With CUDA_EMULATOR_REQUIRE_CCCL=1 (set by CMake
     whenever CUDA_EMULATOR_LIBCUDACXX is configured) the step must run on exactly that folder:
     no skip and no other folder.
"""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
CHECK_CPP = HERE / "check.cpp"

CCCL_PROBE_CPP = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda/std/cmath>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/limits>

static_assert(sizeof(__half) == 2 && alignof(__half) == 2);
static_assert(sizeof(__half_raw) == 2 && alignof(__half_raw) == 2);
static_assert(sizeof(__nv_bfloat16) == 2 && alignof(__nv_bfloat16) == 2);
static_assert(sizeof(__nv_bfloat16_raw) == 2 && alignof(__nv_bfloat16_raw) == 2);
static_assert(offsetof(__half_raw, x) == 0);
static_assert(offsetof(__nv_bfloat16_raw, x) == 0);

int main() {
  __half h_inf = cuda::std::numeric_limits<__half>::infinity();
  __nv_bfloat16 b_nan = cuda::std::numeric_limits<__nv_bfloat16>::quiet_NaN();
  __half_raw hr = static_cast<__half_raw>(h_inf);
  __nv_bfloat16_raw br = static_cast<__nv_bfloat16_raw>(b_nan);
  bool h_is_inf = cuda::std::isinf(h_inf);
  bool b_is_nan = cuda::std::isnan(b_nan);
  uint32_t word = (static_cast<uint32_t>(hr.x) << 16) |
                  (static_cast<uint32_t>(br.x) & 0xFFFEu) |
                  ((h_is_inf && b_is_nan) ? 1u : 0u);
  if (hr.x != 0x7C00u || (br.x & 0x7F80u) != 0x7F80u || !h_is_inf || !b_is_nan) {
    return 1;
  }
  return (word & 1u) == 1u ? 0 : 2;
}
"""


def run(cmd, *, cwd=None, env=None, check=True, timeout=120):
    p = subprocess.run(
        [str(c) for c in cmd],
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check and p.returncode != 0:
        sys.stderr.write(f"CMD FAILED ({p.returncode}): {cmd}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}\n")
        raise subprocess.CalledProcessError(p.returncode, cmd, p.stdout, p.stderr)
    return p


def assert_no_source_tree_headers(cxx, inc_root, extra_flags, src_path):
    p = run(
        [cxx, "-std=c++20", "-fsyntax-only", "-H",
         "-I", inc_root, "-I", inc_root / "include", *extra_flags, src_path],
        check=True,
    )
    repo_str = str(REPO.resolve())
    leaks = [line for line in p.stderr.splitlines() if repo_str in line]
    if leaks:
        sys.exit(f"FAIL: source-tree header leak detected:\n" + "\n".join(leaks[:5]))


def verify_missing_member_falsifier(cxx, inc_root, tmp):
    cases = [
        ("fp16_class", "fp16_class.h", "uint16_t __x;", "", ["-DCUDA_EMU_ENABLE_HALF_CLASSES"]),
        ("cuda_fp16", "include/cuda_fp16.h", "uint16_t __x;", "", []),
        ("cuda_bf16", "include/cuda_bf16.h", "unsigned short __x;", "", []),
    ]
    for label, rel, old, new, extra_flags in cases:
        mut = tmp / f"mut_{label}"
        shutil.copytree(inc_root, mut)
        target = mut / rel
        text = target.read_text()
        if text.count(old) != 1:
            sys.exit(f"FAIL falsifier setup ({label}): expected 1 occurrence of {old!r} in {rel}, found {text.count(old)}")
        target.write_text(text.replace(old, new, 1))
        p = run(
            [cxx, "-std=c++20", "-fsyntax-only",
             "-I", mut, "-I", mut / "include", *extra_flags, CHECK_CPP],
            check=False,
        )
        if p.returncode == 0 or "__x" not in p.stderr:
            sys.exit(f"FAIL falsifier ({label}): missing __x did not fail closed (rc={p.returncode})\n{p.stderr[:800]}")


def verify_consumer(cmake, cxx, prefix, tmp, mode_label, extra_defs):
    src = tmp / f"consumer_{mode_label}"
    bld = tmp / f"build_{mode_label}"
    src.mkdir()
    shutil.copy2(CHECK_CPP, src / "check.cpp")
    defs = " ".join(extra_defs)
    (src / "CMakeLists.txt").write_text(
        f"cmake_minimum_required(VERSION 3.16)\n"
        f"project(half_member_name_consumer LANGUAGES CXX)\n"
        f"set(CMAKE_CXX_STANDARD 20)\n"
        f"find_package(cuda_emulator REQUIRED CONFIG)\n"
        f"add_executable(consumer check.cpp)\n"
        f"target_link_libraries(consumer PRIVATE cuda_emulator::cuda_emulator)\n"
        + (f"target_compile_definitions(consumer PRIVATE {defs})\n" if defs else "")
    )
    run([cmake, "-S", src, "-B", bld,
         f"-DCMAKE_CXX_COMPILER={cxx}",
         f"-DCMAKE_PREFIX_PATH={prefix}"])
    run([cmake, "--build", bld])
    run([bld / "consumer"])


def find_cccl_root():
    env_cccl = os.environ.get("CUDA_EMULATOR_LIBCUDACXX", "").strip()
    if os.environ.get("CUDA_EMULATOR_REQUIRE_CCCL") == "1":
        if not env_cccl or not (pathlib.Path(env_cccl) / "cuda/std/__floating_point/storage.h").is_file():
            sys.exit(f"FAIL CCCL required, but CUDA_EMULATOR_LIBCUDACXX={env_cccl!r} has no cuda/std/__floating_point/storage.h")
        return pathlib.Path(env_cccl)
    if env_cccl and pathlib.Path(env_cccl).is_dir():
        return pathlib.Path(env_cccl)
    for candidate in ("/usr/local/cuda-13.5/include/cccl", "/usr/local/cuda/include/cccl"):
        p = pathlib.Path(candidate)
        if (p / "cuda/std/__floating_point/storage.h").is_file():
            return p
    return None


def verify_cccl_if_available(cxx, inc_root, tmp):
    cccl = find_cccl_root()
    if cccl is None:
        return "skipped (no CCCL headers)"
    probe = tmp / "cccl_probe.cpp"
    probe.write_text(CCCL_PROBE_CPP)
    exe = tmp / "cccl_probe"
    flags = [
        cxx, "-std=c++20",
        "-I", inc_root, "-I", inc_root / "include",
        "-isystem", cccl,
        "-DCUDA_EMU_ENABLE_HALF_CLASSES", "-DCUDA_EMU_ENABLE_VECTORS",
        "-DCCCL_DISABLE_NVFP8_SUPPORT",
    ]
    run([*flags, probe, "-o", exe], check=True)
    run([exe], check=True)

    # Falsifier against CCCL storage.h: dropping __x from fp16_class.h must fail closed.
    mut = tmp / "mut_cccl"
    shutil.copytree(inc_root, mut)
    fp16_cls = mut / "fp16_class.h"
    fp16_cls.write_text(fp16_cls.read_text().replace("uint16_t __x;", "", 1))
    p_bad = run(
        [cxx, "-std=c++20", "-fsyntax-only",
         "-I", mut, "-I", mut / "include",
         "-isystem", cccl,
         "-DCUDA_EMU_ENABLE_HALF_CLASSES", "-DCUDA_EMU_ENABLE_VECTORS",
         "-DCCCL_DISABLE_NVFP8_SUPPORT", probe],
        check=False,
    )
    if p_bad.returncode == 0 or "__x" not in p_bad.stderr:
        sys.exit(f"FAIL CCCL falsifier: missing __x did not fail closed (rc={p_bad.returncode})")
    return f"passed ({cccl})"


def main():
    if len(sys.argv) < 5:
        sys.exit("usage: check.py CXX CMAKE BUILD_DIR PACKAGE_INCLUDE [CONFIG]")
    cxx, cmake, build_dir, pkg_include = sys.argv[1:5]
    config = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else None

    with tempfile.TemporaryDirectory(prefix="half-member-name-") as td:
        tmp = pathlib.Path(td)
        prefix = tmp / "install"
        install_cmd = [cmake, "--install", build_dir, "--prefix", prefix]
        if config:
            install_cmd.extend(["--config", config])
        run(install_cmd)

        inc_root = prefix / pkg_include
        verify_consumer(cmake, cxx, prefix, tmp, "plain", [])
        verify_consumer(cmake, cxx, prefix, tmp, "classes", ["CUDA_EMU_ENABLE_HALF_CLASSES"])

        assert_no_source_tree_headers(cxx, inc_root, [], CHECK_CPP)
        assert_no_source_tree_headers(cxx, inc_root, ["-DCUDA_EMU_ENABLE_HALF_CLASSES"], CHECK_CPP)

        verify_missing_member_falsifier(cxx, inc_root, tmp)
        cccl_status = verify_cccl_if_available(cxx, inc_root, tmp)

    print(f"half_member_name_installed: plain+classes consumer OK, 0 source-tree leaks, 3 missing-member falsifiers OK, CCCL={cccl_status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
