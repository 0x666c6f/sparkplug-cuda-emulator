# SPDX-License-Identifier: Apache-2.0
"""Compile the verified callback probe and its controls against an installed package."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

FIXTURE = Path(__file__).resolve().parents[1] / "installed_runtime_stream_callback_signature"
sys.path.insert(0, str(FIXTURE))

import check


def replay(build, mode, work):
    original = work / "original"
    relocated = work / "relocated package"
    subprocess.run(
        ["cmake", "--install", build, "--config", mode, "--prefix", original],
        check=True, stdout=subprocess.DEVNULL,
    )
    original.rename(relocated)
    check.require(not original.exists(), "original installation prefix is still present")

    for name in ("home", "tmp", "logs"):
        (work / name).mkdir()
    check.ENV = {
        "PATH": os.environ["PATH"], "HOME": str(work / "home"),
        "TMPDIR": str(work / "tmp"), "LC_ALL": "C",
    }
    old_paths = (check.ROOT, build, original)
    check.run_consumer(work, "hosted nominal", relocated, mode, old_paths)
    print("relocated C++17 callback typedef and registration function signatures matched")

    for name, header, mutate, diagnostic in (
        ("wrong_callback_signature", "driver_types.h", check.mutate_callback, check.CALLBACK_ASSERT),
        ("wrong_add_callback_signature", "cuda_runtime_api.h", check.mutate_function, check.FUNCTION_ASSERT),
    ):
        altered = work / f"{name} package"
        shutil.copytree(relocated, altered)
        mutate(altered / "include/cuda-emulator/include" / header)
        check.run_consumer(
            work, name, altered, mode, old_paths + (relocated,),
            expected_rc=None, required_errors=("static assertion failed", diagnostic),
        )
        print(f"control rejected: {diagnostic}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="runtime_callback_signature_") as folder:
        replay(Path(sys.argv[1]).resolve(), sys.argv[2], Path(folder))
