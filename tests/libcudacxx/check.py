# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs IN | OUT | --freeze OUT: the answers of cases.cu (or device.cu) to the 65 cases of cases.h, against golden.txt.

golden.txt has a SHA-256 for each case, of the answers of a GB10 for 65,536 inputs (device.cu and cases.cu, nvcc -fmad=false)."""
import hashlib, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
COUNT, CASES = 65536, 65


def digests(out):
    at, r = 0, {}
    while at < len(out):
        end = out.index(b"\n", at); words = out[end + 1:end + 1 + 8 * COUNT]
        if len(words) != 8 * COUNT: sys.exit("the output ends early")
        r[out[at:end].decode()] = hashlib.sha256(words).hexdigest(); at = end + 1 + 8 * COUNT
    return r


def main():
    if sys.argv[1] == "--inputs":  # the inputs are made by input() of cases.h; the program reads none
        pathlib.Path(sys.argv[2]).write_bytes(bytes(8)); return 0
    if sys.argv[1] == "--freeze":
        for name, digest in digests(pathlib.Path(sys.argv[2]).read_bytes()).items(): print(digest, name)
        return 0
    given = digests(pathlib.Path(sys.argv[1]).read_bytes())
    want = dict(reversed(l.split()) for l in (HERE / "golden.txt").read_text().splitlines())
    if len(want) != CASES or given.keys() != want.keys(): sys.exit(f"not the same cases: {sorted(given.keys() ^ want.keys())}")
    bad = sorted(n for n in want if given[n] != want[n]); print(*bad, f"{CASES} cases with {COUNT:,} inputs each, {len(bad)} not as on the GB10", sep="\n")
    return bool(bad)


if __name__ == "__main__": sys.exit(main())
