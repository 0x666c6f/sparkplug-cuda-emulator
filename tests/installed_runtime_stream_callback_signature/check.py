#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compile-only CUDA 13.5/emulator stream callback signature comparison."""

import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONSUMER = HERE / "consumer"
LIBRARY = ("CMakeLists.txt", "cmake", "emu", "LICENSE", "NOTICE", "LICENSES")
TARGET = "signature"
ASSERTION_COUNT = 2
CALLBACK = "cudaStreamCallback_t"
FUNCTION = "cudaStreamAddCallback"
CALLBACK_ASSERT = "cudaStreamCallback_t signature must match CUDA 13.5"
FUNCTION_ASSERT = "cudaStreamAddCallback signature must match CUDA 13.5"
CALLBACK_PATTERN = re.compile(
    r"\btypedef\s+void\s*\(\s*CUDART_CB\s*\*\s*cudaStreamCallback_t\s*\)\s*\("
)
FUNCTION_PATTERN = re.compile(
    r"\bextern\s+(?:__host__\s+)?cudaError_t\s+CUDARTAPI\s+"
    r"cudaStreamAddCallback\s*\("
)


def require(condition, message):
    if not condition:
        raise SystemExit(f"installed_runtime_stream_callback_signature: FAIL: {message}")


def run(step, command, *, env, work, expected_rc=0):
    done = subprocess.run(
        [str(part) for part in command], cwd=work, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600,
    )
    log = work / "logs" / f"{step}.log"
    log.write_text(
        shlex.join(str(part) for part in command) + "\n" +
        done.stdout + done.stderr + f"exit {done.returncode}\n"
    )
    if expected_rc is None:
        require(done.returncode != 0, f"{step} unexpectedly succeeded")
    else:
        require(done.returncode == expected_rc,
                f"{step} returned {done.returncode}, expected {expected_rc}\n"
                f"{done.stdout}{done.stderr}")
    return done


def without_comments(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def declaration_counts(text):
    clean = without_comments(text)
    return {
        CALLBACK: len(CALLBACK_PATTERN.findall(clean)),
        FUNCTION: len(FUNCTION_PATTERN.findall(clean)),
    }


def audit_declarations(cuda_root, emulator_include):
    cuda_api = (cuda_root / "include" / "cuda_runtime_api.h").read_text()
    cuda_types = (cuda_root / "include" / "driver_types.h").read_text()
    emulator_api = (emulator_include / "cuda_runtime_api.h").read_text()
    emulator_types = (emulator_include / "driver_types.h").read_text()
    cuda = declaration_counts(cuda_api + "\n" + cuda_types)
    emulator = declaration_counts(emulator_api + "\n" + emulator_types)
    missing = []
    for name in (CALLBACK, FUNCTION):
        # CUDA 13.5 has two conditional legacy/per-thread function declarations;
        # the default C++17 consumer compiles one branch. Presence, not raw count,
        # is the CUDA check; the emulator must have one unambiguous declaration.
        if cuda[name] == 0:
            missing.append(f"CUDA 13.5:{name}")
        if emulator[name] != 1:
            missing.append(f"emulator:{name}")
    return {
        "cuda_13_5": cuda,
        "emulator": emulator,
        "overlapping_declaration_counts": {
            name: min(cuda[name], emulator[name]) for name in (CALLBACK, FUNCTION)
        },
        "missing_declarations": missing,
        "notes": [
            "CUDA 13.5 may declare legacy and per-thread cudaStreamAddCallback in conditional branches; the default consumer checks the legacy branch.",
            "No substitute declaration is injected into either header set.",
        ],
        "substitute_declarations_used": False,
    }


def check_cuda_reference(work, env, cuda_root):
    include = cuda_root / "include"
    version = (include / "cuda.h").read_text()
    require("#define CUDA_VERSION 13050" in version,
            f"not CUDA 13.5 headers below {include}")
    obj = work / "cuda-reference.o"
    run("cuda-reference-build",
        ("c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
         f"-I{include}", "-c", CONSUMER / "signature.cpp", "-o", obj),
        env=env, work=work)
    require(obj.is_file() and obj.stat().st_size > 0,
            "CUDA reference did not produce an object file")
    print(f"CUDA 13.5 reference: {ASSERTION_COUNT}/{ASSERTION_COUNT} assertions passed")
    return {
        "root": str(cuda_root), "returncode": 0,
        "assertions": ASSERTION_COUNT, "log": "logs/cuda-reference-build.log",
    }


def check_relocation(prefix, consumer_build, old_paths, expected_rc):
    headers = list(prefix.rglob("driver_types.h"))
    api_headers = list(prefix.rglob("cuda_runtime_api.h"))
    archives = list(prefix.rglob("libcuda_emulator_sim.a"))
    require(len(headers) == 1 and len(api_headers) == 1 and len(archives) == 1,
            "could not identify the relocated emulator headers and archive")
    for script in prefix.rglob("*.cmake"):
        text = script.read_text()
        for old in old_paths:
            require(str(old) not in text, f"{script.name} retains {old}")

    objects = consumer_build / "CMakeFiles" / f"{TARGET}.dir"
    dependencies_path = objects / f"{TARGET}.cpp.o.d"
    flags_path = objects / "flags.make"
    require(flags_path.is_file(), f"missing object flags below {objects}")
    flags = flags_path.read_text().replace("\\ ", " ")
    require(str(prefix) in flags, "consumer flags do not contain the relocated prefix")
    dependencies = ""
    if dependencies_path.is_file():
        dependencies = dependencies_path.read_text().replace("\\\n", " ").replace("\\ ", " ")
    elif expected_rc == 0:
        require(False, f"missing object dependencies below {objects}")
    if dependencies:
        require(str(headers[0]) in dependencies,
                "consumer did not read the relocated driver_types.h")
    for old in old_paths:
        require(str(old) not in dependencies and str(old) not in flags,
                f"consumer retains an original library path: {old}")
    require(not (objects / "link.txt").exists(),
            "object-only consumer unexpectedly generated a link step")
    return headers[0], archives[0]


def run_consumer(work, name, install, mode, old_paths, expected_rc=0, required_errors=()):
    project = work / f"{name} consumer"
    consumer_build = work / f"{name} build"
    shutil.copytree(CONSUMER, project)
    run(f"{name}-configure",
        ("cmake", "-G", "Unix Makefiles", "-S", project, "-B", consumer_build,
         f"-DCMAKE_BUILD_TYPE={mode}", f"-DCMAKE_PREFIX_PATH={install}"),
        env=ENV, work=work)
    done = run(f"{name}-build", ("cmake", "--build", consumer_build, "--parallel", "2"),
               env=ENV, work=work, expected_rc=expected_rc)
    configs = list(install.rglob("cuda_emulator-config.cmake"))
    require(len(configs) == 1, f"{name}: expected one installed package config")
    cache = (consumer_build / "CMakeCache.txt").read_text().splitlines()
    found = [line.split("=", 1)[1] for line in cache if line.startswith("cuda_emulator_DIR:")]
    require(len(found) == 1 and Path(found[0]).resolve() == configs[0].parent.resolve(),
            f"{name}: package did not come from the relocated prefix")
    header, archive = check_relocation(install, consumer_build, old_paths, expected_rc)
    if expected_rc == 0:
        require((consumer_build / "CMakeFiles" / f"{TARGET}.dir" / f"{TARGET}.cpp.o").is_file(),
                f"{name}: object library did not produce {TARGET}.cpp.o")
    output = done.stdout + done.stderr
    for token in required_errors:
        require(token in output, f"{name}: missing expected compiler diagnostic: {token}\n{output}")
    return done, header, archive


def mutate_callback(header):
    text = header.read_text()
    # Change only the second parameter of the callback typedef, not the API declaration.
    pattern = re.compile(
        r"(typedef\s+void\s*\(\s*CUDART_CB\s*\*\s*cudaStreamCallback_t\s*\)\s*\(\s*"
        r"cudaStream_t\s+stream\s*,\s*)cudaError_t(\s+status\b)", re.S)
    changed, count = pattern.subn(r"\1int\2", text, count=1)
    require(count == 1, "callback mutation site is not unique")
    header.write_text(changed)


def mutate_function(header):
    text = header.read_text()
    # Add const to userData only in cudaStreamAddCallback's function declaration.
    pattern = re.compile(
        r"(extern\s+(?:__host__\s+)?cudaError_t\s+CUDARTAPI\s+cudaStreamAddCallback\s*\([^;]*?\b)"
        r"void(\s*\*\s*userData\b)", re.S)
    changed, count = pattern.subn(r"\1const void\2", text, count=1)
    require(count == 1, "function mutation site is not unique")
    header.write_text(changed)


def write_report(work, report):
    (work / "result.json").write_text(__import__("json").dumps(report, indent=2) + "\n")


def main(work, mode, cuda_root):
    global ENV
    require(not work.exists(), f"output directory already exists: {work}")
    work.mkdir(parents=True)
    for name in ("home", "tmp", "logs"):
        (work / name).mkdir()
    ENV = {"PATH": os.environ["PATH"], "HOME": str(work / "home"),
           "TMPDIR": str(work / "tmp"), "LC_ALL": "C"}

    source_text = (CONSUMER / "signature.cpp").read_text()
    require(source_text.count("static_assert(") == ASSERTION_COUNT,
            f"expected {ASSERTION_COUNT} static assertions")
    require(not re.search(r"\bcudaStreamAddCallback\s*\(", source_text),
            "the consumer must not call cudaStreamAddCallback")
    source_headers = [ROOT / "emu" / "include" / name
                      for name in ("driver_types.h", "cuda_runtime_api.h")]
    source_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in source_headers}

    # Build only from a copy of the library's own source files.
    source = work / "library source"
    build = work / "library build"
    prefix = work / "first install"
    source.mkdir()
    for name in LIBRARY:
        origin = ROOT / name
        destination = source / name
        if origin.is_dir():
            shutil.copytree(origin, destination)
        else:
            shutil.copy2(origin, destination)
    run("library-configure",
        ("cmake", "-G", "Unix Makefiles", "-S", source, "-B", build,
         "-DBUILD_TESTING=OFF", f"-DCMAKE_BUILD_TYPE={mode}",
         f"-DCMAKE_INSTALL_PREFIX={prefix}"), env=ENV, work=work)
    run("library-build", ("cmake", "--build", build, "--parallel", "2"),
        env=ENV, work=work)
    run("library-install", ("cmake", "--install", build), env=ENV, work=work)

    # Relocate and remove everything from which the package was built.
    moved = work / "moved install" / "with spaces"
    moved.parent.mkdir()
    prefix.rename(moved)
    shutil.rmtree(source)
    shutil.rmtree(build)
    require(not prefix.exists() and not source.exists() and not build.exists(),
            "an original library path still exists")
    old_paths = (ROOT, source, build, prefix)
    include = moved / "include" / "cuda-emulator" / "include"
    declaration_audit = audit_declarations(cuda_root, include)
    missing = declaration_audit["missing_declarations"]

    reference = None
    if not any(item.startswith("CUDA 13.5:") for item in missing):
        reference = check_cuda_reference(work, ENV, cuda_root)
    if missing:
        write_report(work, {
            "result": "GAP", "gap": True, "gap_only": True,
            "missing_declarations": missing,
            "declaration_audit": declaration_audit,
            "source_headers_unchanged": True,
            "reference": reference,
            "emulator": None,
            "controls": [],
            "runtime_calls": 0,
        })
        print("GAP: missing declaration(s): " + ", ".join(missing))
        print("RESULT: GAP (not a passing comparison)")
        return 1

    normal, _, _ = run_consumer(work, "normal", moved, mode, old_paths)
    print(f"relocated emulator: {ASSERTION_COUNT}/{ASSERTION_COUNT} assertions passed")

    controls = []
    for name, header_name, mutation, assertion in (
        ("wrong_callback_signature", "driver_types.h", mutate_callback, CALLBACK_ASSERT),
        ("wrong_add_callback_signature", "cuda_runtime_api.h", mutate_function, FUNCTION_ASSERT),
    ):
        control_prefix = work / f"{name} install"
        shutil.copytree(moved, control_prefix)
        mutation(control_prefix / "include" / "cuda-emulator" / "include" / header_name)
        control_old_paths = old_paths + (moved,)
        control, _, _ = run_consumer(
            work, name, control_prefix, mode, control_old_paths,
            expected_rc=None, required_errors=("static assertion failed", assertion),
        )
        controls.append({
            "name": name, "passed": True, "returncode": control.returncode,
            "required_errors": ["static assertion failed", assertion],
            "log": f"logs/{name}-build.log",
        })
        print(f"{name} caught: compiler rejected {assertion}")

    require({str(path): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in source_headers} == source_hashes,
            "a source header was modified")
    write_report(work, {
        "result": "PASS", "gap": False, "gap_only": False,
        "missing_declarations": [],
        "declaration_audit": declaration_audit,
        "source_headers_unchanged": True,
        "source_header_sha256": source_hashes,
        "reference": reference,
        "emulator": {
            "prefix": str(moved), "returncode": normal.returncode,
            "assertions": ASSERTION_COUNT, "log": "logs/normal-build.log",
        },
        "controls": controls,
        "runtime_calls": 0,
        "relocation": {
            "moved_prefix": str(moved),
            "original_source_build_install_absent": True,
            "object_only_no_link": True,
        },
    })
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: python3 check.py NEW_DIRECTORY Debug|Release CUDA_13_5_ROOT"
        )
    selected_mode = sys.argv[2]
    if selected_mode not in ("Debug", "Release"):
        raise SystemExit("mode must be Debug or Release")
    try:
        sys.exit(main(Path(sys.argv[1]).resolve(), selected_mode, Path(sys.argv[3]).resolve()))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
