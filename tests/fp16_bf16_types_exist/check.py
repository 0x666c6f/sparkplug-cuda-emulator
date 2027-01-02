# SPDX-License-Identifier: Apache-2.0
"""Replay the FP16/BF16 type macros of the build tree against GB10."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    program = sys.argv[1]
    golden = (HERE / 'gb10.txt').read_bytes()
    output = subprocess.check_output([program], env={'LC_ALL': 'C'})
    if output != golden:
        raise SystemExit('FP16/BF16 type macros or their conversions differ from GB10:\n' + output.decode())
    print('FP16/BF16 type macros match GB10')


if __name__ == '__main__':
    main()
