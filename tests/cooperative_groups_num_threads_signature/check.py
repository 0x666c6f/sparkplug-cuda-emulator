# SPDX-License-Identifier: Apache-2.0
"""Verify the erased thread_group member type with the configured C++ compiler."""

import os
from pathlib import Path
import subprocess
import sys


def main(compiler, emu):
    source = Path(__file__).with_name("signature.cpp")
    command = [compiler, "-std=c++17", "-fsyntax-only", "-I", str(emu),
               "-I", str(emu / "include"), str(source)]
    env = dict(os.environ, LC_ALL="C")
    subprocess.run(command, env=env, check=True)
    wrong = subprocess.run([*command, "-DCHECK_WRONG_RETURN_TYPE"], env=env,
                           capture_output=True, text=True)
    expected = "static assertion failed: thread_group::num_threads exact signature"
    if wrong.returncode <= 0 or expected not in wrong.stderr:
        raise SystemExit(f"Wrong-return control did not fail its signature assertion:\n{wrong.stderr}")
    print("Exact member signature compiled; wrong return type rejected by its static assertion.")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
