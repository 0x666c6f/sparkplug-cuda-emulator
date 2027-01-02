"""Run CTest and log a digest of its complete selected roster."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


SENSITIVE = re.compile(
    r"(?:^|[/_.-])(?:alloc[a-z_]*|assert[a-z]*|async|atomic|barrier|buffer|callback|cassert|"
    r"cluster|concurr[a-z]*|context|cooperative|copy|device|dispatch|dsmem|event|fiber|fence|"
    r"graph|launch|lifetime|lock|malloc|mbarrier|mem[a-z_]*|mutex|occupancy|ordering|parallel|"
    r"pipeline|race|runtime|sched[a-z_]*|semaphore|shared|smem|stream|surface|sync|texture|"
    r"thread|tsan|warp)(?:$|[/_.-])", re.I
)
DEBUG_CORE = frozenset({
    "driver_launch_check", "driver_launch_check_races",
    "runtime_copy_side_check", "runtime_copy_side_check_races",
})
# Select these literals when present without requiring them in every checkout.
DEBUG_NAMED_REPLAYS = frozenset({
    "cg_sparse_partition",
    "fixed_array_copies",
    "inline_ptx_acquire_release_v2_aligned_installed",
    "inline_ptx_ordered_v2_scope_handoff_installed",
})
VALID_NAME = re.compile(r"[A-Za-z0-9_.+-]+")


def debug_required(paths):
    return not paths or any(
        path in {
            "CMakeLists.txt", "CMakePresets.json", ".github/ci/cpu-roster.py", ".github/workflows/cpu.yml",
            "emu/api.h", "emu/api.cpp", "emu/cuda_emu.cpp", "emu/cuda_emu.h", "tests/fixtures.cmake",
        }
        or path.startswith("cmake/")
        or path.endswith(("/tests.cmake", "/CMakeLists.txt"))
        or SENSITIVE.search(path)
        for path in paths
    )


def changed_paths(base, required):
    if not re.fullmatch(r"[0-9a-f]{40}", base) or set(base) == {"0"}:
        if required:
            raise ValueError("the PR base SHA is missing")
        return []
    paths = subprocess.check_output(["git", "diff", "--name-only", "--no-renames", "-z", base, "HEAD", "--"])
    return [path.decode("utf-8", "surrogateescape") for path in paths.split(b"\0") if path]


def roster(build, pattern=None):
    command = ["ctest", "--test-dir", str(build), "--show-only=json-v1"]
    if pattern:
        command += ["-R", pattern]
    tests = json.loads(subprocess.check_output(command))["tests"]
    names = [entry["name"] for entry in tests]
    if not names or len(set(names)) != len(names) or not all(VALID_NAME.fullmatch(name) for name in names):
        raise ValueError("CTest roster is empty, duplicate, or contains an unsupported name")
    disabled = [entry["name"] for entry in tests if any(
        prop["name"] == "DISABLED" and prop["value"] for prop in entry.get("properties", [])
    )]
    if disabled:
        raise ValueError(f"disabled CTest entries: {disabled}")
    return sorted(names)


def roster_digest(names):
    return hashlib.sha256(("\n".join(sorted(names)) + "\n").encode()).hexdigest()


def emit(kind, names):
    print(f"CPU CTest {kind} {len(names)} {roster_digest(names)}", flush=True)


def parity(release, debug):
    released, debugged = roster(release), roster(debug)
    if released != debugged:
        raise ValueError(f"Release-only: {sorted(set(released) - set(debugged))}; "
                         f"Debug-only: {sorted(set(debugged) - set(released))}")
    emit("parity", released)


def run(build, selection, jobs):
    registered = roster(build)
    command = ["ctest", "--test-dir", str(build), "--parallel", str(jobs),
               "--output-on-failure", "--no-tests=error"]
    if selection == "targeted":
        selected = [
            name for name in registered
            if name in DEBUG_CORE or name in DEBUG_NAMED_REPLAYS or SENSITIVE.search(name)
        ]
        if not DEBUG_CORE.issubset(selected):
            raise ValueError(f"missing Debug core tests: {sorted(DEBUG_CORE - set(selected))}")
        pattern = "^(" + "|".join(re.escape(name) for name in selected) + ")$"
        if len(pattern) >= 100000:
            raise ValueError("targeted CTest pattern exceeds the supported command size")
        registered = roster(build, pattern)
        if not set(selected).issubset(registered):
            raise ValueError("CTest omitted a targeted test")
        command += ["-R", pattern]
    emit(f"roster {selection}", registered)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    classify = sub.add_parser("classify")
    classify.add_argument("base")
    classify.add_argument("--pull-request", action="store_true")
    compare = sub.add_parser("parity")
    compare.add_argument("release", type=Path)
    compare.add_argument("debug", type=Path)
    execute = sub.add_parser("run")
    execute.add_argument("build", type=Path)
    execute.add_argument("selection", choices=("full", "targeted"))
    execute.add_argument("jobs", type=int)
    args = parser.parse_args()
    if args.action == "classify":
        print(str(debug_required(changed_paths(args.base, args.pull_request))).lower())
    elif args.action == "parity":
        parity(args.release, args.debug)
    else:
        run(args.build, args.selection, args.jobs)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
