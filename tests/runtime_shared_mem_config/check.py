# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess
import sys


def compare(expected, observed):
    if observed != expected:
        raise ValueError(f"expected GB10 trace {expected!r}, observed {observed!r}")


if __name__ == "__main__":
    fixture = Path(__file__).parent
    probe = sys.argv[1]
    expected = (fixture / "shared.gb10.tsv").read_bytes()
    expected_control = (fixture / "cache.gb10.tsv").read_bytes()
    compare(expected, subprocess.run([probe], check=True, capture_output=True).stdout)
    control = subprocess.run([probe, "--cache"], check=True, capture_output=True).stdout
    compare(expected_control, control)
    try:
        compare(expected, control)
    except ValueError as error:
        print(f"Wrong configuration selector rejected: {error}")
    else:
        sys.exit("Wrong configuration selector passed")
