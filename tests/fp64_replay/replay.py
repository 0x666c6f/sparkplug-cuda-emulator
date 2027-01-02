"""The replay of the *_fp64 fixtures: FN of a double against a GB10, on the CPU and by itself. A fixture's check.py calls run(FOLDER, FN, CONTROLS), with other names of edges.txt and families.txt
for a function of two answers.

check.cpp is built with -DFN as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true, and asks the fixture's edges.txt and the first chunks
of 2^20 words of each family of its words.h (families.txt has the GB10's digests of 16): one in Debug, two in Release. Then the answers made wrong, and, in Release, copies
of the header that change one step of the sequence: each has to be refused, on the edges and the first chunk of each family. An argument is the include directory of an
installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
CHUNKS = {"Debug": 1, "Release": 2}


def replay(job):
    build, mode, control, emu, work, folder, fn, controls, edges_file, families_file, arity, multi = job
    EDGES = sum(not l.startswith("#") for l in (folder / edges_file).read_text().splitlines())
    CONTROLS = controls
    out = pathlib.Path(work, f"{fn}-{build}-{mode}-{list(CONTROLS).index(control) if control else 'header'}")
    out.mkdir()
    if control:
        text, (old, new) = (emu / "device_math.h").read_text(), CONTROLS[control]
        if text.count(old) != 1: return [f"{control}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", f"-I{folder}", f"-DFN={fn}", f"-DARITY={arity}", *(["-DMULTI_NAN_AS_CLASS"] if multi else []), HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    chunks = 1 if control else CHUNKS[build]
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", folder / edges_file, folder / families_file, str(chunks), *wrong], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=600)
        e, _, edges, _, _, c, _, asked, _, _ = r.stdout.split()
        e, edges, c, asked = map(int, (e, edges, c, asked))
        good = edges == EDGES and asked == 3 * chunks and ((e, c) == (edges, asked) if wrong else (e + c > 0 if control else e + c == 0))
        lines.append(f"{build} {mode}, {control or ('answers made wrong' if wrong else 'the header')}: {e} of {edges} edges and {c} of {asked} chunks refused{'' if good else ', NOT as due'}")
        bad += not good
    return lines, bad


def run(folder, fn, controls, edges_file="edges.txt", families_file="families.txt", arity=1, multi_nan_as_class=False):
    folder = pathlib.Path(folder).resolve()
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work, folder, fn, controls, edges_file, families_file, arity, multi_nan_as_class) for b in BUILDS for m in MODES for control in (None, *(controls if b == "Release" else ()))]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0
