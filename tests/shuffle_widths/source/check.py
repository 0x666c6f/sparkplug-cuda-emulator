# SPDX-License-Identifier: Apache-2.0
"""Check a defined shuffle source or a CPU-only refusal using a moved package."""

import hashlib
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile


def run(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True, timeout=60).stdout


def main():
    mode, build, config = sys.argv[1:]
    if mode not in ("live", "absent", "ballot"):
        sys.exit(f"unknown shuffle source test: {mode}")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    source = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="shuffle-source-") as directory:
        work = Path(directory)
        first, moved, consumer = (work / name for name in ("first", "moved", "consumer"))
        run("cmake", "--install", Path(build).resolve(), "--config", config, "--prefix", first)
        first.rename(moved)
        run("cmake", "-S", source, "-B", consumer, f"-DCMAKE_BUILD_TYPE={config}",
            f"-DCMAKE_PREFIX_PATH={moved}")
        cache = (consumer / "CMakeCache.txt").read_text().splitlines()
        package = next(line.partition("=")[2] for line in cache if line.startswith("cuda_emulator_DIR:PATH="))
        if not Path(package).resolve().is_relative_to(moved):
            sys.exit(f"consumer did not use the moved package: {package}")
        run("cmake", "--build", consumer, "--parallel", "2")
        if mode == "ballot":
            program = consumer / "ballot_sparse_conversion"
            def results(mode):
                return subprocess.run([program, mode], check=True, capture_output=True, timeout=10).stdout

            cuda_int = results("int")
            api_one = results("bool")
            hashes = tuple(hashlib.sha256(data).hexdigest() for data in (cuda_int, api_one))
            expected = (
                "3780210b7d2376c257381cf27597f35fc48a817141cc81aec05eed3c42311cc7",
                "96463d72033d8646f34bc21800b530802d157baed7d092fa49190d06a668a5ac",
            )
            if hashes != expected:
                sys.exit(f"sparse ballot digests {hashes}, expected {expected}")
            differences = sum(cuda_int[i:i + 4] != api_one[i:i + 4] for i in range(0, len(cuda_int), 4))
            if differences != 1552:
                sys.exit(f"boolean-predicate control changed {differences} words, expected 1552")
            print("3840 sparse ballot words per API, 1552 words distinguish the boolean-predicate control")
            return

        program = consumer / "shuffle_source"
        if mode == "live":
            print(run(program, "live"), end="")
            return

        diagnostic = "cuda_emu: a shuffle reads a lane that does not take part in it"
        for order in ("legacy", "ascending", "descending"):
            result = subprocess.run([program, "absent"], env={**os.environ, "CUDA_EMU_WARP_ORDER": order},
                                    capture_output=True, text=True, timeout=10)
            if result.returncode != -signal.SIGABRT or result.stdout or diagnostic not in result.stderr:
                sys.exit(f"{order}: exit {result.returncode}, stdout={result.stdout!r}, stderr={result.stderr!r}")
            print(f"{order}: {result.stderr.strip()}")


if __name__ == "__main__":
    main()
