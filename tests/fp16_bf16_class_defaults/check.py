# SPDX-License-Identifier: Apache-2.0
"""The members of CUDA's FP16 and BF16 classes that no other test reads, against a GB10 (gb10.txt):

    python3 -IB check.py PROGRAM                          the probe as this build made it
    python3 -IB check.py --installed CXX BUILD CONFIG     the probe built from the installed package alone, moved elsewhere, and
                                                          two faults put into its fp16_class.h, each of which must be refused

The four default constructors, as T{} (CUDA gives +0 bits), and the volatile assignment of a volatile raw, read back through
operator T##_raw() const volatile, for all 65,536 codes of __half and of __nv_bfloat16. probe.cu is the source that nvcc ran on the
GB10, unchanged; the output must be the GB10's byte for byte."""
import pathlib, shutil, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
GB10 = (HERE / "gb10.txt").read_bytes()
FAULTS = {  # in fp16_class.h of the installed package: (the line as it is, the line with the fault)
    "the volatile assignment drops the lowest bit": (
        "inline volatile T& T::operator=(const volatile T##_raw& r) volatile { return code = r.x, *this; }",
        "inline volatile T& T::operator=(const volatile T##_raw& r) volatile { return code = uint16_t(r.x & 0xFFFEu), *this; }"),
    "the default constructor gives a word that is not zero": (
        "    T() = default;                                                          \\",
        "    T() : __x(1) {}                                                         \\"),
}


def run(*cmd, **more):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, timeout=300, **more)
    if p.returncode:
        raise SystemExit(f"{' '.join(map(str, cmd))} failed ({p.returncode}):\n{p.stdout.decode(errors='replace')[-1500:]}{p.stderr.decode(errors='replace')[-1500:]}")
    return p.stdout


def judge(out):
    if out == GB10:
        return ""
    got, want = out.decode(errors="replace").splitlines(), GB10.decode().splitlines()
    first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
    return f"not the GB10's output, first at line {first + 1}: {got[first] if first < len(got) else '(none)'!r} and not {want[first] if first < len(want) else '(none)'!r}"


def installed(cxx, build, config):
    with tempfile.TemporaryDirectory(prefix="fp16-bf16-class-") as folder:
        work = pathlib.Path(folder)
        run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config or "Release", "--prefix", work / "first")
        moved = work / "moved"; (work / "first").rename(moved)
        inside = moved / "include/cuda-emulator"
        sim = next(moved.rglob("libcuda_emulator_sim.a"))
        header = inside / "fp16_class.h"
        if not header.is_file():
            raise SystemExit(f"the installed package has no fp16_class.h at {header}")
        flags = [cxx, "-std=c++17", "-w", "-O2", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off",
                 f"-I{inside}", f"-I{inside}/include"]
        def program(name):
            run(*flags, "-x", "c++", "-include", "launch_ex.h", "-include", "cuda_builtins.h", "-DCUDA_EMU_ENABLE_HALF_CLASSES",
                "-c", HERE / "probe.cu", "-o", work / f"{name}.o")
            run(*flags, "-c", HERE / "shared_region.cpp", "-o", work / f"{name}-region.o")
            run(cxx, "-pthread", work / f"{name}.o", work / f"{name}-region.o", sim, "-o", work / name)
            p = subprocess.run([work / name], capture_output=True, timeout=120)
            return p.stdout if p.returncode == 0 else f"exit {p.returncode}: {p.stderr.decode(errors='replace')[-300:]}".encode()
        why = judge(program("probe"))
        if why:
            raise SystemExit(f"installed: {why}")
        print("installed and moved: the GB10's output, byte for byte")
        text = header.read_text()
        for name, (old, new) in FAULTS.items():
            if text.count(old) != 1:
                raise SystemExit(f"fault {name!r}: its line is not in fp16_class.h once")
            header.write_text(text.replace(old, new))
            try:
                why = judge(program("fault"))
            finally:
                header.write_text(text)
            if not why:
                raise SystemExit(f"fault {name!r} was not refused")
            print(f"fault refused, {name}: {why}")


def main():
    if sys.argv[1] == "--installed":
        return installed(*sys.argv[2:5])
    p = subprocess.run([sys.argv[1]], capture_output=True, timeout=120)
    why = judge(p.stdout) if p.returncode == 0 else f"exit {p.returncode}: {p.stderr.decode(errors='replace')[-300:]}"
    if why:
        raise SystemExit(why)
    print("the four default constructors give +0, and 65,536 of 65,536 codes of __half and of __nv_bfloat16 come back from the volatile assignment: the GB10's output, byte for byte")


if __name__ == "__main__":
    main()
