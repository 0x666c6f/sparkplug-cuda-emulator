# SPDX-License-Identifier: Apache-2.0
"""Replay the retained named-barrier partial-participation case after package relocation."""
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
RETAINED = HERE.parent / "named_barriers"
ORDERS = ("legacy", "descending", "interleaved:5")
REFUSAL = "warps at one named barrier give different counts, or only some of them one"


def main():
    cxx, build, config, include_dir, lib_dir, archive = sys.argv[1:]
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="named-barrier-installed-") as directory:
        work = Path(directory)
        first, moved = work / "first", work / "relocated"
        subprocess.run(["cmake", "--install", build, "--config", config, "--prefix", first],
                       check=True, stdout=subprocess.DEVNULL, timeout=60)
        first.rename(moved)
        assert not first.exists()
        consumer = work / "consumer"
        consumer.mkdir()
        shutil.copyfile(HERE / "replay.cpp", consumer / "replay.cpp")
        for name in ("golden.h", "kernels.h"):
            shutil.copyfile(RETAINED / name, consumer / name)
        include = moved / include_dir / "cuda-emulator"
        replay = consumer / "replay"
        flags = [cxx, "-std=c++17", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init",
                 "-fno-strict-aliasing", "-ffp-contract=off", "-pthread",
                 f"-I{include}", f"-I{include / 'include'}", "-O0" if config == "Debug" else "-O3"]
        subprocess.run([*flags, "replay.cpp", moved / lib_dir / archive, "-o", replay],
                       cwd=consumer, check=True, timeout=60)
        for order in ORDERS:
            env = dict(os.environ, CUDA_EMU_WARP_ORDER=order)
            subprocess.run([replay], env=env, check=True, timeout=20)
            invalid = subprocess.run([replay, "mixed-count"], env=env, capture_output=True, text=True, timeout=20)
            assert invalid.returncode == -signal.SIGABRT and REFUSAL in invalid.stderr, (order, invalid)
    print("GB10 three_and_one: 512 exact words, three orders, mixed participation rejected")


if __name__ == "__main__":
    main()
