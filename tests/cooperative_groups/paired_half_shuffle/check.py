# SPDX-License-Identifier: Apache-2.0
"""Group shuffles, reductions and scans of __half2 and __nv_bfloat162 fail to compile, as in CUDA 13.5.

nvcc 13.5.79 for sm_121a rejects all 16 forms (shfl, reduce, inclusive_scan
and exclusive_scan, each on a static tile and a coalesced group, for both
paired types) with "Type is not compatible with device shuffle", because
those types are not trivially copyable in CUDA's headers. Each form is a
separate build here and must fail with the same message; the scalar
__half and __nv_bfloat16 controls must compile.
"""
import subprocess
import sys

MESSAGE = "Type is not compatible with device shuffle"


def build(cmake, tree, config, target):
    command = [cmake, "--build", tree, "--target", target]
    if config:
        command += ["--config", config]
    return subprocess.run(command, capture_output=True, text=True, timeout=240)


def main(cmake, tree, config=""):
    ok = build(cmake, tree, config, "cg_paired_half_accepted")
    if ok.returncode:
        raise SystemExit(f"scalar controls did not compile:\n{ok.stdout[-2000:]}{ok.stderr[-2000:]}")
    for pair, name in enumerate(("__half2", "__nv_bfloat162")):
        for form in range(8):
            run = build(cmake, tree, config, f"cg_paired_half_reject_{pair}_{form}")
            out = run.stdout + run.stderr
            if run.returncode == 0 or MESSAGE not in out:
                raise SystemExit(f"{name} form {form} was not rejected with the expected diagnostic:\n{out[-2000:]}")
    print(f"16 paired-half forms rejected with '{MESSAGE}', scalar controls compile")


if __name__ == "__main__":
    main(*sys.argv[1:])
