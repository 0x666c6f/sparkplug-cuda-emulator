#!/usr/bin/env python3
"""Compare installed Driver JIT options and signatures with CUDA 13.5.

Usage: python3 -IB check.py NEW_DIRECTORY [CC] [CXX] [CUDA_INCLUDE]
"""

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIBRARY = ("CMakeLists.txt", "cmake", "emu", "LICENSE", "NOTICE", "LICENSES")
LANGUAGES = (("c11", "c", "c11"), ("cpp17", "cpp", "c++17"))
ORDERS = (
    ("driver_first", ("cuda.h", "cuda_runtime_api.h")),
    ("runtime_first", ("cuda_runtime_api.h", "cuda.h")),
)


def require(condition, message):
    if not condition:
        raise SystemExit(f"installed_driver_jit_option_abi: FAIL: {message}")


def cuda_version(include):
    header = include / "cuda.h"
    if not header.is_file() or not (include / "cuda_runtime_api.h").is_file():
        return None
    match = re.search(
        r"(?m)^\s*#define\s+CUDA_VERSION\s+(\d+)", header.read_text(errors="replace")
    )
    return int(match.group(1)) if match else None


def find_cuda(explicit):
    if explicit is not None:
        candidate = Path(explicit).resolve()
        require(cuda_version(candidate) == 13050, f"CUDA 13.5 headers not found at {candidate}")
        return candidate
    candidates = (
        Path("/usr/local/cuda-13.5/include"),
        Path("/usr/local/cuda/include"),
    )
    for candidate in candidates:
        if cuda_version(candidate) == 13050:
            return candidate.resolve()
    raise SystemExit(
        "installed_driver_jit_option_abi: FAIL: local CUDA 13.5 headers were not found; "
        "pass CUDA_INCLUDE explicitly"
    )


def main(work):
    require(work != ROOT and ROOT not in work.parents, "the work directory must be outside the source tree")
    require(not work.exists(), f"work directory already exists: {work}")
    work.mkdir(parents=True)
    for name in ("home", "tmp", "logs", "bin", "reports"):
        (work / name).mkdir()

    clean = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(work / "home"),
        "TMPDIR": str(work / "tmp"),
        "LC_ALL": "C",
    }
    record = {"result": "RUNNING", "probes": {}, "comparisons": {}, "package": {}}

    def run(step, *command):
        done = subprocess.run(
            [str(part) for part in command],
            cwd=work,
            env=clean,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        log = work / "logs" / f"{step}.log"
        log.write_text(
            f"{shlex.join(str(part) for part in command)}\n"
            f"{done.stdout}{done.stderr}exit {done.returncode}\n"
        )
        return done

    def must(step, *command):
        done = run(step, *command)
        require(
            done.returncode == 0,
            f"{step} returned {done.returncode}; see {work / 'logs' / (step + '.log')}",
        )
        return done

    # Build from a disposable copy, then remove everything the install came from.
    source = work / "source"
    build = work / "build"
    first = work / "first install"
    source.mkdir()
    for name in LIBRARY:
        if (ROOT / name).is_dir():
            shutil.copytree(ROOT / name, source / name)
        else:
            shutil.copy(ROOT / name, source / name)

    cc = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("CC", "gcc")
    cxx = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("CXX", "g++")
    explicit_cuda = sys.argv[4] if len(sys.argv) > 4 else None
    cuda = find_cuda(explicit_cuda)
    record["compilers"] = {"c11": cc, "cpp17": cxx}
    must(
        "library-configure",
        "cmake",
        "-G",
        "Unix Makefiles",
        "-S",
        source,
        "-B",
        build,
        "-DBUILD_TESTING=OFF",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_CXX_COMPILER={cxx}",
        f"-DCMAKE_INSTALL_PREFIX={first}",
    )
    must("library-build", "cmake", "--build", build, "--parallel", "1")
    must("library-install", "cmake", "--install", build)

    moved = work / "relocated package" / "with spaces"
    moved.parent.mkdir()
    first.rename(moved)
    shutil.rmtree(source)
    shutil.rmtree(build)
    for script in moved.rglob("*.cmake"):
        text = script.read_text()
        for old in (source, build, first):
            require(str(old) not in text, f"{script} retains {old}")

    package_include = moved / "include" / "cuda-emulator"
    include = package_include / "include"
    require((include / "cuda.h").is_file(), "installed cuda.h is missing")
    require((include / "cuda_runtime_api.h").is_file(), "installed cuda_runtime_api.h is missing")
    record["package"] = {
        "installed": str(moved),
        "installed_include": str(include),
        "installed_package_include": str(package_include),
        "cuda_include": str(cuda),
        "cuda_version": cuda_version(cuda),
    }

    def check_include_trace(done, package, step):
        expected_include = include if package == "installed" else cuda
        require(
            str(expected_include) in done.stderr,
            f"{step} did not read the expected include tree",
        )
        if package == "installed":
            require(str(ROOT / "emu") not in done.stderr, f"{step} read a source-tree header")
            require(str(source) not in done.stderr, f"{step} read the disposable source")
            require(str(build) not in done.stderr, f"{step} read the disposable build")

    def include_args(package):
        if package == "installed":
            return ("-I", include, "-I", package_include)
        return ("-I", cuda)

    def positive(package, language, extension, standard, order):
        source_file = HERE / "probes" / f"{language}_{order}_positive.{extension}"
        compiler = cc if language == "c11" else cxx
        executable = work / "bin" / f"{package}-{language}-{order}"
        step = f"{package}-{language}-{order}-positive"
        compiled = run(
            step + "-compile",
            compiler,
            f"-std={standard}",
            "-w",
            "-H",
            *include_args(package),
            source_file,
            "-o",
            executable,
        )
        key = f"{package}/{language}/{order}/positive"
        case = record["probes"].setdefault(key, {})
        case["expected"] = "compile, check signatures, and run"
        case["compile_returncode"] = compiled.returncode
        check_include_trace(compiled, package, step)
        require(compiled.returncode == 0, f"{step} did not compile; see its log")

        executed = run(step + "-run", executable)
        case["run_returncode"] = executed.returncode
        require(executed.returncode == 0, f"{step} did not run; see its log")
        require(
            "cuModuleLoadDataEx.signature=match\n" in executed.stdout
            and "cuLinkCreate.signature=match\n" in executed.stdout,
            f"{step} did not report both signature checks",
        )
        report = work / "reports" / f"{package}-{language}-{order}.txt"
        report.write_text(executed.stdout)
        case["report"] = str(report)
        case["report_sha256"] = hashlib.sha256(executed.stdout.encode()).hexdigest()
        case["signature_checks"] = "cuModuleLoadDataEx and cuLinkCreate"
        case["result"] = "PASS"

    def negative(package, language, extension, standard, order):
        source_file = HERE / "probes" / f"{language}_{order}_negative.{extension}"
        compiler = cc if language == "c11" else cxx
        step = f"{package}-{language}-{order}-negative"
        # Do not use -w: both deliberate controls must produce visible errors.
        done = run(
            step,
            compiler,
            f"-std={standard}",
            "-fsyntax-only",
            "-H",
            *include_args(package),
            source_file,
        )
        key = f"{package}/{language}/{order}/negative"
        case = record["probes"].setdefault(key, {})
        case["expected"] = "reject incompatible signature and wrong enum value"
        case["returncode"] = done.returncode
        check_include_trace(done, package, step)
        require(done.returncode != 0, f"{step} was not rejected")
        require(
            "negative_control_signature" in done.stderr,
            f"{step} did not show the incompatible-signature diagnostic",
        )
        require(
            "negative_control_enum" in done.stderr,
            f"{step} did not show the wrong-enum diagnostic",
        )
        require("error:" in done.stderr, f"{step} did not show a compiler error")
        case["result"] = "PASS"

    for package in ("installed", "cuda"):
        for language, extension, standard in LANGUAGES:
            for order, _headers in ORDERS:
                positive(package, language, extension, standard, order)
                negative(package, language, extension, standard, order)

    # Each installed report must exactly match the corresponding CUDA report.
    for language, _extension, _standard in LANGUAGES:
        for order, _headers in ORDERS:
            installed = (work / "reports" / f"installed-{language}-{order}.txt").read_text()
            reference = (work / "reports" / f"cuda-{language}-{order}.txt").read_text()
            key = f"{language}/{order}"
            match = installed == reference
            record["comparisons"][key] = {
                "match": match,
                "installed_sha256": hashlib.sha256(installed.encode()).hexdigest(),
                "cuda_sha256": hashlib.sha256(reference.encode()).hexdigest(),
            }
            require(match, f"ABI report mismatch for {key}")

    record["result"] = "PASS"
    (work / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    positive_count = sum(key.endswith("/positive") for key in record["probes"])
    negative_count = sum(key.endswith("/negative") for key in record["probes"])
    require(positive_count == 8 and negative_count == 8, "unexpected probe count")
    print(
        f"installed_driver_jit_option_abi: {positive_count} positive probes passed; "
        f"{negative_count} incompatible-signature/wrong-enum controls were rejected; "
        f"{len(record['comparisons'])} ABI reports matched"
    )
    print(f"evidence: {work / 'result.json'}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or len(sys.argv) > 5:
        raise SystemExit("usage: python3 check.py NEW_DIRECTORY [CC] [CXX] [CUDA_INCLUDE]")
    main(Path(sys.argv[1]).resolve())
