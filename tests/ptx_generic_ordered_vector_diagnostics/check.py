# SPDX-License-Identifier: Apache-2.0
"""Check a CPU-only PTX refusal and a supported load against a relocated package."""
import json
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile

CASES = {
    "load": ("ld.acquire.cta.v8.b8", "ld.acquire.cta.shared.b16", "-DGENERIC_V8_B8"),
    "store": ("st.release.cta.v8.b16", "st.release.cta.shared.b16", "-DGENERIC_V8_B16_STORE"),
}


def run(*command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    if result.returncode:
        sys.exit(f"{command[0]} exited {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def check(family, mode, translator, cxx, library, includes, work, config):
    raw, lowered, report, executable = (
        work / name for name in ("replay.raw.ii", "replay.ii", "report.json", "replay"))
    source = Path(__file__).with_name(f"{family}.cpp")
    bad, good, define = CASES[family]
    diagnostic = f"unsupported PTX {bad}: unsupported opcode"
    flags = ["-std=c++17", "-O0" if config == "Debug" else "-O2", "-pthread", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE",
             "-fno-extern-tls-init", "-ffp-contract=off", "-DCUDA_EMU_CORE_TYPES_ONLY"]
    defines = [define] if mode == "refuse" else []
    run(cxx, *flags, *defines, *(f"-I{path}" for path in includes),
        "-DCUDA_EMULATOR_TRANSLATE_PTX", "-E", "-x", "c++", source, "-o", raw)
    command = [sys.executable, "-IB", translator, raw, "-o", lowered, "--report", report]
    if mode == "refuse":
        strict = subprocess.run([*command, "--strict"], capture_output=True, text=True, timeout=30)
        if (strict.returncode != 1 or strict.stdout or not strict.stderr.rstrip().endswith(diagnostic)
                or lowered.exists() or report.exists()):
            sys.exit(f"strict probe did not refuse before output: {strict.returncode}: {strict.stderr}")
        print(f"strict translation: {diagnostic}; no output or report")
        run(*command)
        expected = {"lowered": {}, "refused": {bad: 1}}
    else:
        run(*command, "--strict")
        expected = {"lowered": {good: 1}, "refused": {}}

    actual = json.loads(report.read_text())
    if actual != expected:
        sys.exit(f"instruction report {actual!r}, expected {expected!r}")
    run(cxx, *flags, lowered, library, "-o", executable)
    if mode == "control":
        print(run(executable), end="")
        return
    trap = subprocess.run([executable], capture_output=True, text=True, timeout=10)
    if trap.returncode != -signal.SIGABRT or trap.stdout or f"cuda_emu: {diagnostic}" not in trap.stderr:
        sys.exit(f"runtime probe: exit {trap.returncode}, stdout={trap.stdout!r}, stderr={trap.stderr!r}")
    print(trap.stderr.strip())



if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    family, mode, translator, compiler, build, config, lib_relative, include_relative, archive_name = sys.argv[1:]
    if family not in CASES or mode not in ("refuse", "control"):
        sys.exit(f"unknown diagnostic {family}/{mode}")

    lib_relative, include_relative = Path(lib_relative), Path(include_relative)
    if any(path.is_absolute() or ".." in path.parts for path in (lib_relative, include_relative)):
        sys.exit("installed probe requires prefix-relative library and header directories")
    with tempfile.TemporaryDirectory(prefix=f"generic-ordered-vector-{family}-") as directory:
        work = Path(directory)
        first, moved = work / "first", work / "moved"
        run("cmake", "--install", Path(build).resolve(), "--config", config, "--prefix", first)
        first.rename(moved)
        archive = moved / lib_relative / archive_name
        headers = moved / include_relative / "cuda-emulator"
        if not archive.is_file() or not (headers / "cuda_builtins.h").is_file():
            sys.exit("the moved package lacks the simulator archive or installed headers")
        check(family, mode, translator, compiler, archive, (headers, headers / "include"), work, config)
