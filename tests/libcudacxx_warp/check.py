"""python3 -IB check.py PROGRAM ORDER...              compares the program's answers with those of a GB10 in golden.txt, once for each order of the lanes (CUDA_EMU_WARP_ORDER)
python3 -IB check.py --faults CXX LIBCUDACXX SIM_LIBRARY K     the emulator with fault K of FAULTS: the cases that it touches have to differ, and no others
python3 -IB check.py --refused CXX LIBCUDACXX      what does not compile, as with nvcc, and what does
python3 -IB check.py --installed BUILD_DIR LIBCUDACXX [PART] installs package to a clean prefix and runs standalone find_package consumer + wrong-mask control
python3 -IB check.py --freeze OUTPUT               prints golden.txt from the output of a run on the GPU

golden.txt has for each case of cases.h the number of answers and their SHA-256."""
import concurrent.futures, hashlib, os, pathlib, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
OVERLAY = HERE / "overlay"
CASES, ANSWERS = 49, 11804672
DEFINITIONS = ("CCCL_DISABLE_FP16_SUPPORT", "CUDA_EMU_ENABLE_VECTORS")
FLAGS = ["-std=c++17", *(f"-D{name}" for name in DEFINITIONS), "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init"]
SOME, ALL, WHOLE = {"up", "down", "xor", "idx"}, {"any", "all"}, {"every", "high"}
# In cccl_warp.h: what is there, what is there instead, and the families of cases whose answers have to change.
FAULTS = [
    ("if (source == from) got = sent;", "if (source >= from) got = sent;", SOME),  # over some lanes: the last lane that anyone reads, and not the lane's own source
    ("in[2] = {word, from};", "in[2] = {word, from == 17u ? 16u : from};", SOME | WHOLE),  # over a warp: lane 16 for lane 17
    ("mine - by >= bound;", "mine - by > bound;", {"up", "every", "high"}),
    ("first | (by & ~segment);", "first | (by & ~segment & (~mask ? 31u : 30u));", {"idx", "every", "high"}),  # over a warp: an index without its lowest bit
    ("in[2] = {mask, value};", "in[2] = {mask, value & ~1u};", ALL),
    ("return any_bits(mask, in << mine);", "return any_bits(mask, in << mine) & ~2u;", ALL),
]


def digests(stream):
    r = {}
    while head := stream.readline():
        name, n = head.decode().split(); words = stream.read(8 * int(n))
        if len(words) != 8 * int(n): sys.exit("the output ends early")
        r[name] = f"{n} {hashlib.sha256(words).hexdigest()}"
    return r


def answers(program, order, seed):
    with subprocess.Popen([program, "values", str(seed)], stdout=subprocess.PIPE, env=dict(os.environ, CUDA_EMU_WARP_ORDER=order)) as p: given = digests(p.stdout)
    if p.returncode: sys.exit(f"{order}: the program ended with {p.returncode}")
    want = {l.split()[2]: " ".join(l.split()[:2]) for l in (HERE / "golden.txt").read_text().splitlines()}
    if len(want) != CASES or sum(int(v.split()[0]) for v in want.values()) != ANSWERS or given.keys() != want.keys(): sys.exit(f"not the same cases: {sorted(given.keys() ^ want.keys())}")
    return sorted(n for n in want if given[n] != want[n])


def fault_overlay(destination, index):
    old, new, _ = FAULTS[index]
    shutil.copytree(OVERLAY, destination)
    header = destination / "cccl_warp.h"
    text = header.read_text()
    if text.count(old) != 1:
        sys.exit(f"{old} is {text.count(old)} times in {header.name}")
    header.write_text(text.replace(old, new))


def check_fault(program, index):
    _, replacement, families = FAULTS[index]
    bad = answers(program, "legacy", 1)
    if {name.split("_")[0] for name in bad} != families:
        sys.exit(f"{replacement}: {bad} differ, expected families {sorted(families)}")
    print(f"fault {index}: caught in {len(bad)} cases ({', '.join(sorted(families))})", flush=True)


def fault(cxx, root, library, index):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        overlay = tmp / "overlay"
        fault_overlay(overlay, index)
        subprocess.run(
            [cxx, *FLAGS, "-O2", "-I", overlay / "include", "-I", CORE, "-I", CORE / "include",
             "-isystem", root, HERE / "check.cpp", library, "-pthread", "-o", tmp / "check"],
            check=True,
        )
        check_fault(tmp / "check", index)


def refused_against(cxx, inc_base, root, overlay):
    head = '#include "cuda_builtins.h"\n#include <cuda/warp>\nnamespace cd = cuda::device;\n'
    sources = [("data must be bitwise comparable", "bool f(float v) { return cd::warp_match_all(v); }"), ("data must be bitwise comparable", "struct P { char a; int b; };\nauto f(P v) { return cd::warp_match_any(v); }"),
               ("non-void pointers are not allowed", "auto f(int* v) { return cd::warp_shuffle_idx(v, 0); }"), ("must be a power of 2", "auto f(int v) { return cd::warp_shuffle_up<3>(v, 0); }"),
               ("must be a power of 2", "auto f(int v) { return cd::warp_shuffle_xor<64>(v, 1); }"), ("no matching function", "auto f(int v) { return cd::warp_match_any(v, 7u); }"),
               ("lane_mask::all_active() of cuda/warp is not supported", "auto f() { return cd::lane_mask::all_active(); }"),
               (None, "auto f(void* v) { return cd::warp_shuffle_idx(v, 0); }\nauto g(int v) { return cd::warp_shuffle_xor<8>(v, 1); }\nauto h(cd::lane_mask m) { return cd::lane_mask{(uint32_t)__match_any_sync(m.value(), 1u) & __activemask() & __ballot_sync(~0u, true)}; }")]
    on = ["-DCUDA_EMU_ENABLE_MATCH_SYNC", "-DCUDA_EMU_ENABLE_ACTIVEMASK"]
    jobs = [(want, head + s, []) for want, s in sources] + [(None, head + sources[-1][1], ["-DCCCL_ENABLE_ASSERTIONS"]), (None, "#include <cuda/ptx>\n#include <cuda/warp>\n#include <cuda/warp>\n" + head + sources[-1][1], ["-O2"])]

    def one(job):
        want, source, more = job
        p = subprocess.run([cxx, *FLAGS, *on, *more, "-I", str(overlay / "include"), "-I", str(inc_base), "-I", str(inc_base / "include"), "-isystem", str(root), "-c", "-x", "c++", "-", "-o", "/dev/null"], input=source, env=dict(os.environ, LC_ALL="C"), capture_output=True, text=True)
        if (p.returncode == 0) != (want is None) or want and want not in p.stderr: return f"not as expected:\n{source}\n{p.stderr[:1500]}"
    with concurrent.futures.ThreadPoolExecutor(4) as pool: bad = [b for b in pool.map(one, jobs) if b]
    print(*bad, f"{len(jobs)} sources, {len(bad)} not as they should", sep="\n")
    return bool(bad)


def refused(cxx, root):
    return refused_against(cxx, CORE, root, OVERLAY)


def installed(build_dir, root, part=None):
    target_by_part = {
        "orders_0": "warp_ok",
        "orders_1": "warp_ok",
        "wrong_mask": "warp_wrong_mask",
        "wrong_sparse_source": "warp_wrong_sparse_source",
        "wrong_full_source": "warp_wrong_full_source",
        "refusals": None,
    }
    if part is not None and part not in target_by_part:
        sys.exit(f"invalid installed warp partition: {part}")
    parts = list(target_by_part) if part is None else [part]
    targets = sorted({target_by_part[name] for name in parts if target_by_part[name]})

    build_dir = pathlib.Path(build_dir).resolve()
    repo_root = HERE.parents[1].resolve()
    cache = (build_dir / "CMakeCache.txt").read_text()
    build_type = next((l.split("=", 1)[1].strip() for l in cache.splitlines() if l.startswith("CMAKE_BUILD_TYPE:")), "Release")
    cxx = next((l.split("=", 1)[1].strip() for l in cache.splitlines() if l.startswith("CMAKE_CXX_COMPILER:")), "g++")
    launcher = next((line.split("=", 1)[1] for line in cache.splitlines()
                     if line.startswith("CMAKE_CXX_COMPILER_LAUNCHER:")), "")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        prefix = tmp / "install"
        src = tmp / "consumer"
        bld = tmp / "build"
        (src / "libcudacxx_warp").mkdir(parents=True)
        (src / "atomics_fence").mkdir(parents=True)
        shutil.copytree(OVERLAY, src / "overlay")
        fault_overlay(src / "fault_0", 0)
        fault_overlay(src / "fault_1", 1)
        subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(prefix)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "-IB", str(repo_root / "tools/check_core.py"), "--package", str(prefix)], check=True)
        shutil.copy2(HERE / "cases.h", src / "libcudacxx_warp/cases.h")
        shutil.copy2(HERE / "check.cpp", src / "libcudacxx_warp/check.cpp")
        shutil.copy2(HERE.parent / "atomics_fence/cases.h", src / "atomics_fence/cases.h")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(warp_installed_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator REQUIRED CONFIG)\n"
            "function(add_warp_probe tgt overlay)\n"

            "  add_executable(${tgt} libcudacxx_warp/check.cpp)\n"
            "  target_link_libraries(${tgt} PRIVATE cuda_emulator::cuda_emulator)\n"
            "  set_target_properties(${tgt} PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)\n"
            f'  target_include_directories(${{tgt}} SYSTEM PRIVATE "{pathlib.Path(root).resolve()}")\n'
            "  target_include_directories(${tgt} PRIVATE ${overlay}/include)\n"
            f"  target_compile_definitions(${{tgt}} PRIVATE {' '.join(DEFINITIONS)})\n"
            "endfunction()\n"
            "add_warp_probe(warp_ok overlay)\n"
            "add_warp_probe(warp_wrong_mask overlay)\n"
            "add_warp_probe(warp_wrong_sparse_source fault_0)\n"
            "add_warp_probe(warp_wrong_full_source fault_1)\n"
            "target_compile_definitions(warp_wrong_mask PRIVATE CUDA_EMU_WARP_FAULT_WRONG_MASK)\n"
        )
        subprocess.run(
            ["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}", f"-DCMAKE_PREFIX_PATH={prefix}", f"-DCMAKE_CXX_COMPILER={cxx}",
             f"-DCMAKE_CXX_COMPILER_LAUNCHER={launcher}", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"],
            check=True, stdout=subprocess.DEVNULL,
        )
        if targets:
            subprocess.run(["cmake", "--build", str(bld), "--parallel", "2", "--target", *targets], check=True, stdout=subprocess.DEVNULL)
        metadata = [bld / "CMakeCache.txt", bld / "compile_commands.json"]
        for target in targets:
            target_dir = bld / "CMakeFiles" / f"{target}.dir"
            metadata.extend((target_dir / "link.txt", *target_dir.rglob("*.d")))
        for meta in metadata:
            if meta.is_file() and str(repo_root) in meta.read_text():
                sys.exit(f"installed consumer referenced source tree in {meta.name}")
        orders = ("legacy", "ascending", "descending", "interleaved:3")
        indexed_orders = list(enumerate(orders))
        for name, schedules in (("orders_0", indexed_orders[:2]), ("orders_1", indexed_orders[2:])):
            if name not in parts:
                continue
            for idx, order in schedules:
                bad = answers(str(bld / "warp_ok"), order, 1 + 991 * idx)
                if bad:
                    sys.exit(f"installed {build_type} ({order}): differed from GB10 golden.txt in {bad}")
                print(f"installed {build_type} ({order}): {CASES} cases, {ANSWERS:,} answers bit-exact with GB10")
        if "orders_0" in parts:
            subprocess.run([str(bld / "warp_ok"), "cases"], check=True)
        if "wrong_mask" in parts:
            bad_mask = answers(str(bld / "warp_wrong_mask"), "legacy", 1)
            if bad_mask != ["lane_mask"]:
                sys.exit(f"installed wrong-mask control expected only ['lane_mask'], got {bad_mask}")
            print(f"installed wrong-mask caught in {bad_mask}")
        for i, name in enumerate(("wrong_sparse_source", "wrong_full_source")):
            if name in parts:
                check_fault(str(bld / target_by_part[name]), i)
        if "refusals" in parts and refused_against(cxx, prefix / "include/cuda-emulator", root, src / "overlay"):
            sys.exit("installed refused probes failed")
        print(f"installed {build_type} consumer: {', '.join(parts)} passed, no source-tree links")


def main():
    if sys.argv[1] == "--faults": return fault(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    if sys.argv[1] == "--refused": return refused(*sys.argv[2:])
    if sys.argv[1] == "--installed": return installed(*sys.argv[2:])
    if sys.argv[1] == "--freeze":
        with open(sys.argv[2], "rb") as f: print(*(f"{v} {n}" for n, v in digests(f).items()), sep="\n")
        return 0
    with concurrent.futures.ThreadPoolExecutor(2) as pool: found = list(pool.map(lambda i: answers(sys.argv[1], sys.argv[2 + i], 1 + 991 * i), range(len(sys.argv) - 2)))
    for order, bad in zip(sys.argv[2:], found): print(f"{order}: {CASES} cases, {ANSWERS:,} answers, not as on the GPU: {bad or 'none'}")
    return any(found)


if __name__ == "__main__": sys.exit(main())
