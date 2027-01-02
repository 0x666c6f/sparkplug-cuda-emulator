"""CUDA's warp matrix functions in the emulator against a GB10. check.py PROGRAM PART

device   the digests in gb10.txt: all overloads, layouts and strides, with the registers of every fragment
stops    what must stop, with its words
addresses    PROGRAM is that of addresses.cu: which addresses and strides run, with the bits of gb10-addresses.txt, and that all others stop

check.py PROGRAM table LINES writes those of gb10-addresses.txt from the lines of addresses.cu on a GB10.
check.py PROGRAM digests CAPTURE writes the lines of gb10.txt. check.py PROGRAM compare CAPTURE SEED says where a capture differs."""
import hashlib
import itertools
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(program, *part):
    return subprocess.run([program, *part], stdout=subprocess.PIPE, check=True).stdout


def results(program, words):
    """(name, bytes) of each result."""
    at = 0
    for line in run(program, "names").decode().splitlines():
        size, name = line.split(" ", 1)
        yield name, words[at:at + int(size)]
        at += int(size)
    assert at == len(words), (at, len(words))


def digests(program, words):
    return [f"{hashlib.sha256(part).hexdigest()[:16]} {name}" for name, part in results(program, words)]


def device(program):
    want = [line for line in (HERE / "gb10.txt").read_text().splitlines() if line and line[0] != "#"]
    words = run(program, "run")
    have = digests(program, words)
    assert len(want) == len(have)
    wrong = [f"{b}: a GB10 has {a.split()[0]}" for a, b in zip(want, have) if a != b]
    print("\n".join(wrong + [f"{len(want)} digests, {len(words)} bytes, {len(wrong)} digests differ"]))
    assert not wrong


def compare(program, capture, seed):
    other, count = Path(capture).read_bytes(), 0
    for (name, a), (_, b) in zip(results(program, run(program, "run", seed)), results(program, other)):
        if a != b:
            wrong = [i for i in range(0, len(a), 4) if a[i:i + 4] != b[i:i + 4]]
            count += len(wrong)
            print(f"{name}: {len(wrong)} words differ, first at byte {wrong[0]}: {a[wrong[0]:wrong[0] + 4][::-1].hex()}, a GB10 has {b[wrong[0]:wrong[0] + 4][::-1].hex()}")
    print(f"{len(other) // 4} words, {count} differ")


ADDRESS, REFUSED, OTHER = (*(f"a load or a store of a matrix fragment: a GB10 {what}" for what in (
    "refuses this address, and CUDA asks for one on 32 bytes", "refuses this stride, and CUDA asks for steps of 16 bytes")),
                          "load_matrix_sync or store_matrix_sync: the lanes of a warp have different addresses or strides")
OUTSIDE, ABSENT, MIXED = "a warp instruction outside a running lane", "a warp instruction this lane does not take part in", "the lanes of a warp are at different instructions"
STOPS = {"host": OUTSIDE, "host_product": OUTSIDE, "null": ADDRESS, "address": ADDRESS, "bytes_stride": REFUSED, "short": "store_matrix_sync: a stride shorter than a line", "short_cut": "store_matrix_sync: a stride shorter than a line", "other_address": OTHER,
         "other_stride": OTHER, "other_layout": MIXED, "other_saturation": MIXED, "absent": ABSENT, "absent_load": ABSENT}


def stops(program):
    for part, words in STOPS.items():
        done = subprocess.run([program, "stop", part], stderr=subprocess.PIPE, text=True)
        assert done.returncode == -6 and f"cuda_emu: {words} (" in done.stderr, f"{part}: {done.returncode} {done.stderr}"
    assert subprocess.run([program, "stop", "none"]).returncode == 0
    print(f"{len(STOPS)} calls stopped, each with its words")


def groups(lines):
    """(name and way, [(number, error, digest)]) of the lines of addresses.cu."""
    cases = [(int(number), what, int(error), digest) for number, what, error, digest in
             ((w[0], " ".join(w[1:-4]), w[-2], w[-1]) for w in map(str.split, lines))]
    return [(what, [(n, e, d) for n, _, e, d in part]) for what, part in itertools.groupby(cases, lambda c: c[1])]


def each(program, numbers):
    """(number, words, status) of each case, run on its own."""
    found = re.findall(r"^case (\d+)\n(.*?)^status (-?\d+)$", run(program, "each", *numbers).decode(), re.S | re.M)
    assert [number for number, _, _ in found] == numbers
    return found


def table(lines):
    """For each fragment and way: . for a case that ran and x for error 716."""
    for what, part in groups(lines):
        assert {error for _, error, _ in part} <= {0, 716}
        yield what, part, "".join("x" if error else "." for _, error, _ in part)


def line_of(what, part, marks):
    return f"{hashlib.sha256(' '.join(d for (_, _, d), mark in zip(part, marks) if mark == '.').encode()).hexdigest()[:16]} {part[0][0]} {marks} {what}"


def stopped(rows):
    """The numbers of the cases that must stop, with their marks. A type of 2, 4 or 8 bytes leaves out the distances that are not whole elements."""
    numbers = {}
    for _, first, marks, _ in rows:
        left = [k for k in range(22) if k >= 11 or len(marks) == 22 or (0, 1, 2, 4, 8, 12, 16, 20, 24, 32, 48)[k] % {21: 2, 20: 4, 17: 8}[len(marks)] == 0]
        assert len(left) == len(marks)
        numbers |= {str(int(first) + k): mark for k, mark in zip(left, marks) if mark != "."}
    return numbers


def addresses(program):
    want = [line.split(" ", 3) for line in (HERE / "gb10-addresses.txt").read_text().splitlines() if line and line[0] != "#"]
    all_others = subprocess.run([program, "but", *stopped(want)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert all_others.returncode == 0, f"a case that a GB10 runs: {all_others.stderr[-300:]}"
    names = groups(all_others.stdout.splitlines())
    have = {what: hashlib.sha256(" ".join(d for _, _, d in part).encode()).hexdigest()[:16] for what, part in names}
    wrong = [f"{what}: {have.get(what)}, a GB10 has {digest}" for digest, _, _, what in want if have.get(what) != digest]
    stops_ = stopped(want)

    for number, rest, status in each(program, list(stops_)):
        if not (status == "-6" and any(rest.startswith(f"cuda_emu: {w} (") for w in (ADDRESS, REFUSED))):
            wrong.append(f"case {number}: {status} {rest[:200]}")
    print("\n".join(wrong + [f"{sum(len(part) for _, part in names)} cases with the bits of a GB10, {len(stops_)} stop, {len(wrong)} wrong"]))
    assert not wrong


if __name__ == "__main__":
    program, part = sys.argv[1:3]
    if part == "digests":
        print("\n".join(digests(program, Path(sys.argv[3]).read_bytes())))
    elif part == "compare":
        compare(program, *sys.argv[3:5])
    elif part == "table":
        print("\n".join(line_of(*row) for row in table(Path(sys.argv[3]).read_text().splitlines())))
    else:
        {"device": device, "stops": stops, "addresses": addresses}[part](program)
