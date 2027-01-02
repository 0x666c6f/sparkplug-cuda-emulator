"""Replay GB10 vector rnorm against source or relocated package headers."""
import concurrent.futures
import hashlib
import itertools
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
RESCALE = "  if (reciprocal) return m == __builtin_inf() ? 0.0 : F::mul(scale, F::rsqrt_refined(q));"


def read_rows(name):
    return [line.split() for line in (HERE / name).read_text().splitlines()
            if line and not line.startswith("#")]


def compare(executable, inputs, expected, families):
    result = subprocess.run([executable], input=inputs, capture_output=True,
                            check=True, timeout=120).stdout
    actual = [value for (value,) in struct.iter_unpack("<Q", result)]
    edge_mismatches = sum(got != want for got, want in zip(actual, expected, strict=True))
    digests = []
    for family, chunk, digest in families:
        data = subprocess.run([executable, family, chunk], capture_output=True,
                              check=True, timeout=120).stdout
        if len(data) != 8 * (1 << 18):
            raise ValueError(f"Wrong result length for family {family} chunk {chunk}")
        wrong = bytes([data[0] ^ 1]) + data[1:]
        actual_digest = hashlib.sha256(data).hexdigest()
        digests.append((actual_digest != digest, hashlib.sha256(wrong).hexdigest() != digest))
    return edge_mismatches, sum(actual != (want ^ 1) for actual, want in zip(actual, expected, strict=True)), tuple(map(sum, zip(*digests)))


def replay(headers, work, mode, toolkit, ftz, inputs, expected, families):
    flags = ["-DCUDA_EMU_FTZ"] if ftz else []
    label = f"{mode} {'ftz' if ftz else 'keep'} -DCUDA_EMU_MATH_TOOLKIT={toolkit}"
    out = work / f"{mode}-{toolkit}-{ftz}"
    out.mkdir()
    executable = out / "replay"
    command = [os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra",
               "-ffp-contract=off", *BUILDS[mode], *flags,
               f"-DCUDA_EMU_MATH_TOOLKIT={toolkit}", f"-I{out}", f"-I{headers}",
               f"-I{headers / 'include'}", str(HERE / "replay.cpp"), "-o", str(executable)]
    subprocess.run(command, check=True, timeout=120)
    edges, wrong_edges, (chunks, wrong_chunks) = compare(executable, inputs, expected, families)
    lines = [
        f"{label}, the header: {edges} of {len(expected)} edges and {chunks} of {len(families)} chunks refused",
        f"{label}, answers made wrong: {wrong_edges} of {len(expected)} edges and {wrong_chunks} of {len(families)} chunks refused",
    ]
    good = edges == chunks == 0 and wrong_edges == len(expected) and wrong_chunks == len(families)
    if mode == "Release":
        text = (headers / "device_math.h").read_text()
        if text.count(RESCALE) != 1:
            raise ValueError("Final reciprocal scaling control must match exactly once")
        (out / "device_math.h").write_text(
            text.replace(RESCALE, RESCALE.replace("F::mul(scale,", "F::mul(F::mul(0.5, scale),")))
        subprocess.run(command, check=True, timeout=120)
        sample = [row for row in families if row[1] == "0"]
        wrong_edges, _, (wrong_chunks, _) = compare(executable, inputs, expected, sample)
        lines.append(
            f"{label}, final reciprocal scale halved: {wrong_edges} of {len(expected)} edges "
            f"and {wrong_chunks} of {len(sample)} chunks refused"
        )
        good = good and wrong_edges > 0 and wrong_chunks == len(sample)
    return good, lines


def main():
    headers = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    requested = os.environ.get("CUDA_EMU_RNORM_BUILD")
    modes = (requested,) if requested else tuple(BUILDS)
    rows = read_rows("edges.txt")
    if len(rows) != 11321:
        raise ValueError("Expected 11,321 edge rows")
    inputs = b"".join(struct.pack("<i40Q", int(dim), *(int(word, 16) for word in words))
                      for dim, *words, _ in rows)
    expected = [int(row[-1], 16) for row in rows]
    families = read_rows("families.txt")
    if [(int(f), int(c)) for f, c, _ in families] != list(itertools.product(range(3), range(16))):
        raise ValueError("Expected 48 ordered family digests")

    with tempfile.TemporaryDirectory() as work, concurrent.futures.ThreadPoolExecutor(4) as pool:
        jobs = []
        for mode, toolkit, ftz in itertools.product(modes, (13000, 13050), (False, True)):
            selected = families if mode == "Release" else [row for row in families if row[1] == "0"]
            jobs.append(pool.submit(replay, headers, Path(work), mode, toolkit, ftz,
                                    inputs, expected, selected))
        passed = True
        for job in jobs:
            good, lines = job.result()
            print(*lines, sep="\n", flush=True)
            passed = passed and good
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
