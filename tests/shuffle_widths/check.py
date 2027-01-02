# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved

The four shuffles in parts of a warp, 12 types, 6 widths, and operands from INT_MIN to INT_MAX: against the bytes of a GB10 and against the rule of PTX, written here once more.
Controls: a wrong width, as on the GB10, and six faults in the headers of a moved package."""
import concurrent.futures, lzma, os, pathlib, shutil, struct, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; SIZES = [4, 4, 8, 8, 8, 8, 4, 8, 2, 4, 2, 4]; WIDTHS, LANES, ORDERS = 6, 32, ("legacy", "descending", "seeded:7", "interleaved:3")
KERNELS = {"index": (("index",), 24), "partner": (("xor", "up", "down"), 32)}  # the shuffles, and the rows of operands
INDEX = "__shfl_sync(uint32_t mask, T v, int lane, int width = 32) { return emu::shuffle_index(mask, v, uint32_t(lane), uint32_t(width)); }"
XOR = "int lanes, int width = 32) { return emu::shuffle<0>(mask, v, uint32_t(lanes), uint32_t(width)); }"
IN_INDEX, IN_XOR_UP = "inline T shuffle_index(uint32_t mask, T v, uint32_t from, uint32_t width = 32) {", "inline T shuffle(uint32_t mask, T v, uint32_t o, uint32_t width = 32) {"
FAULTS = {  # a name: the kernel that notices, the shuffles that are wrong then, and the change
    "index: the width left out": ("index", "index", "nvcc.h", INDEX, INDEX.replace("uint32_t(width)", "32u")),
    "index: a negative lane as lane 0": ("index", "index", "nvcc.h", INDEX, INDEX.replace("uint32_t(lane)", "uint32_t(lane < 0 ? 0 : lane)")),
    "index: the width left out for 16 bits": ("index", "index", "cuda_emu.h", IN_INDEX, IN_INDEX + " if (sizeof(T) == 2) width = 32;"),
    "xor: the width left out": ("partner", "xor", "nvcc.h", XOR, XOR.replace("uint32_t(width)", "32u")),
    "xor: a negative operand as 0": ("partner", "xor", "nvcc.h", XOR, XOR.replace("uint32_t(lanes)", "uint32_t(lanes < 0 ? 0 : lanes)")),
    "xor and up: the width left out for 16 bits": ("partner", "xor up", "cuda_emu.h", IN_XOR_UP, IN_XOR_UP + " if (sizeof(T) == 2) width = 32;"),
}
bad = []
def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
def run(*c):
    p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
    if p.returncode: sys.exit(f"{' '.join(map(str, c))}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")


def operand(way, n, i):
    """As source() of index.cu and operand() of partner.cu"""
    if way == "index":
        same = (-1, -2, -7, -16, -31, -32, -33, -1000003, -2**31, -2**31 + 13, 2**31 - 1, 64, 75, 255, 265, 65558)
        return same[n] if n < 16 else (-i, -1 - i, i - 32, i + 1, i - 1, 5 * i - 77, -2**31 + 3 * i if i % 2 else 2**31 - 1 - 3 * i, 31 - i + 32 * (i - 16))[n - 16]
    same = (1, 2, 4, 8, 16, 3, 7, 15, 31, 0, 20, 9, -1, -2, -16, -32, -1000003, -2**31, -2**31 + 5, 2**31 - 1, 32, 81, 65542)
    return same[n] if n < 23 else (i, 31 - i, i ^ (i + 1), i ^ (i - 1), -i, 5 * i - 77, 1 << i % 5, -2**31 + i if i % 2 else 2**31 - 1 - i, 256 * i + 32 - i)[n - 23]
def source(way, n, i, width):
    """The lane that lane i reads. An index goes around in the part. Up, down and xor leave a lane its own value where they lead out of the part, but an xor to a lane below the part reads it."""
    o = operand(way, n, i) & 31; first = i // width * width; last = first + width - 1
    if way == "index": return first + o % width
    j = {"xor": i ^ o, "up": i - o, "down": i + o}[way]; return j if j <= last and (way == "xor" or j >= first) else i
def rule(kernel, width_of=lambda w: w):
    ways, rows = KERNELS[kernel]; data = b"".join(struct.pack("<4H", *(x & 65535 for x in (0x3C01 + 0x123 * i, 0xC005 - 0x211 * i, 0x1F03 + 0x307 * i, 0x4009 + 0x105 * i))) for i in range(LANES))
    lanes = {way: [source(way, n, i, width_of(1 << w)) for w in range(WIDTHS) for n in range(rows) for i in range(LANES)] for way in ways}
    return data + b"".join(data[8 * at:8 * at + size].ljust(8, b"\xA5") for way in ways for size in SIZES for at in lanes[way])
def unlike(kernel, got, want):
    """How many answers of each shuffle"""
    ways, rows = KERNELS[kernel]; each = 12 * WIDTHS * rows * LANES
    if len(got) != len(want): return {"length": len(got)}
    n = [(i // 8 - LANES) // each for i in range(0, len(want), 8) if got[i:i + 8] != want[i:i + 8]]; return {way: n.count(w) for w, way in enumerate(ways) if n.count(w)}
def text(u): return ", ".join(f"{c:,} answers of {w} unlike" for w, c in u.items()) or "the bytes of the GB10"
def words(program, order="legacy"): return subprocess.run([program], capture_output=True, timeout=120, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}).stdout


def project(work, config, moved, name, *targets):
    own = work / name; own.mkdir(); [shutil.copy(HERE / f, own) for f in ("CMakeLists.txt", "index.cu", "partner.cu", "main.cpp")]
    run("cmake", "-S", own, "-B", own / "out", f"-DCMAKE_BUILD_TYPE={config}", f"-DCMAKE_PREFIX_PATH={moved}"); run("cmake", "--build", own / "out", "--parallel", 2, *targets)
    if str(moved) not in (own / "out/CMakeCache.txt").read_text(): sys.exit("the project took another package")
    return own / "out"
def fault(work, config, moved, n, name):
    kernel, _, file, old, new = FAULTS[name]; other = work / f"fault{n}"; shutil.copytree(moved, other); header = other / "include/cuda-emulator" / file; t = header.read_text()
    if t.count(old) != 1: sys.exit(f"{name}: not in {file}")
    header.write_text(t.replace(old, new)); return words(project(work, config, other, f"faulty{n}", "--target", f"{kernel}_plain") / f"{kernel}_plain")


def main(build, config):
    gb10, wrong = ({k: lzma.decompress((HERE / f"{k}-gb10{end}.xz").read_bytes()) for k in KERNELS} for end in ("", "-wrong-width"))
    for k in KERNELS:
        say(f"{k}, rule", rule(k) == gb10[k], text(unlike(k, rule(k), gb10[k]))); u = unlike(k, wrong[k], gb10[k])
        say(f"{k}, wrong width on the GB10", rule(k, lambda w: 16 if w == 32 else 2 * w) == wrong[k] and set(u) == set(KERNELS[k][0]), text(u))
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(2) as pool:
        work = pathlib.Path(folder); run("cmake", "--install", build, "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        right = pool.submit(project, work, config, moved, "right"); faults = {n: pool.submit(fault, work, config, moved, i, n) for i, n in enumerate(FAULTS)}; out = right.result()
        for k in KERNELS:
            for kind in ("plain", "races", "classes"):
                u = [unlike(k, words(out / f"{k}_{kind}", o), gb10[k]) for o in ORDERS]; say(f"{k}, {kind}", not any(u), f"{text(next(filter(None, u), {}))}, in {len(ORDERS)} orders of the lanes")
            got = words(out / f"{k}_wrong_width"); say(f"{k}, wrong width", got == wrong[k], f"{text(unlike(k, got, gb10[k]))}, the same as on the GB10: {got == wrong[k]}")
        for name, f in faults.items(): u = unlike(FAULTS[name][0], f.result(), gb10[FAULTS[name][0]]); say(f"fault, {name}", sorted(u) == sorted(FAULTS[name][1].split()), text(u))
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main(pathlib.Path(sys.argv[1]).resolve(), sys.argv[2])
