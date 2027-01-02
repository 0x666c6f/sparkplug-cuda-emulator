#!/usr/bin/env python3
"""Check installed memory-pool descriptor ABI and raw two-TU round trips."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

KIT = Path(__file__).resolve().parent
LOCATION = "cudaMemLocation"
ACCESS = "cudaMemAccessDesc"
POOL = "cudaMemPoolProps"
TYPES = (LOCATION, ACCESS, POOL)
HOST_KEYS = {
    "pointer_size", "size_t_size", "int_size", "uint_size", "ushort_size",
    "uchar_size", "location_type_size", "access_flags_size",
    "allocation_type_size", "handle_type_size",
}
REQUIRED_KEYS = {
    LOCATION: {
        "size", "align", "type", "id", "deviceId", "localityDomainId",
        "type_size", "id_size", "deviceId_size", "localityDomainId_size",
    },
    ACCESS: {
        "size", "align", "location", "flags", "location_size", "flags_size",
        "location_align",
    },
    POOL: {
        "size", "align", "allocType", "handleTypes", "location",
        "win32SecurityAttributes", "maxSize", "usage", "reserved", "reserved1",
        "allocType_size", "handleTypes_size", "location_size", "pointer_size",
        "maxSize_size", "usage_size", "reserved_size", "reserved1_size",
        "location_align",
    },
}


def run(command, check=True):
    command = [str(part) for part in command]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if check and result.returncode:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(command)}\n"
            f"{result.stdout}{result.stderr}"
        )
    return result


def compile_object(cxx, source, include, obj, deps):
    obj.parent.mkdir(parents=True, exist_ok=True)
    run([
        cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror",
        "-I", include, "-MMD", "-MF", deps, "-c", source, "-o", obj,
    ])
    header = (include / "driver_types.h").resolve()
    if str(header) not in deps.read_text():
        raise RuntimeError(f"dependency file does not name {header}: {deps}")


def build_probe(cxx, include, work):
    obj = work / "abi.o"
    deps = work / "abi.d"
    compile_object(cxx, KIT / "abi_probe.cpp", include, obj, deps)
    exe = work / "abi"
    run([cxx, obj, "-o", exe])
    return exe


def build_roundtrip(cxx, include, work):
    for name in ("producer", "consumer"):
        compile_object(
            cxx, KIT / f"{name}.cpp", include,
            work / f"{name}.o", work / f"{name}.d",
        )
    exe = work / "roundtrip"
    run([cxx, work / "producer.o", work / "consumer.o", "-o", exe])
    return exe


def parse_abi(text):
    host = None
    rows = {}
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        values = {}
        for field in fields[1:]:
            key, separator, value = field.partition("=")
            if not separator:
                raise ValueError(f"malformed ABI field: {field}")
            values[key] = int(value)
        if fields[0] == "host":
            if host is not None:
                raise ValueError("duplicate host ABI row")
            host = values
        elif fields[0] in TYPES:
            if fields[0] in rows:
                raise ValueError(f"duplicate ABI row {fields[0]}")
            rows[fields[0]] = values
        else:
            raise ValueError(f"unexpected ABI row {fields[0]}")
    if host is None or set(rows) != set(TYPES):
        raise ValueError(f"incomplete ABI output: {text}")
    if not HOST_KEYS <= host.keys():
        raise ValueError(f"incomplete host ABI row: {host}")
    for name in TYPES:
        if not REQUIRED_KEYS[name] <= rows[name].keys():
            raise ValueError(f"incomplete {name} ABI row: {rows[name]}")
    return host, rows


def compare_abi(actual_host, actual, expected_host, expected):
    errors = []
    for key in sorted(set(actual_host) | set(expected_host)):
        if actual_host.get(key) != expected_host.get(key):
            errors.append(
                f"host.{key}: installed {actual_host.get(key, '<missing>')}, "
                f"CUDA {expected_host.get(key, '<missing>')}"
            )
    for name in TYPES:
        for key in sorted(set(actual[name]) | set(expected[name])):
            if actual[name].get(key) != expected[name].get(key):
                errors.append(
                    f"{name}.{key}: installed {actual[name].get(key, '<missing>')}, "
                    f"CUDA {expected[name].get(key, '<missing>')}"
                )
    return errors


def raw_errors(data, host, rows, name):
    if sys.byteorder != "little":
        raise RuntimeError("this fixture requires a little-endian host ABI")
    row = rows[name]
    location = rows[LOCATION]
    errors = []
    if len(data) != row["size"]:
        errors.append(f"raw {name} size: expected {row['size']}, got {len(data)}")

    if name == ACCESS:
        specs = [
            (f"{ACCESS}.location.type", row["location"] + location["type"],
             host["location_type_size"], 6),
            (f"{ACCESS}.location.id", row["location"] + location["id"],
             host["int_size"], 0x2211),
            (f"{ACCESS}.flags", row["flags"], host["access_flags_size"], 5),
        ]
    elif name == POOL:
        specs = [
            (f"{POOL}.allocType", row["allocType"],
             host["allocation_type_size"], 2),
            (f"{POOL}.handleTypes", row["handleTypes"],
             host["handle_type_size"], 8),
            (f"{POOL}.location.type", row["location"] + location["type"],
             host["location_type_size"], 6),
            (f"{POOL}.location.id", row["location"] + location["id"],
             host["int_size"], 0x4433),
            (f"{POOL}.win32SecurityAttributes", row["win32SecurityAttributes"],
             host["pointer_size"], 0x1122334455667788),
            (f"{POOL}.maxSize", row["maxSize"], host["size_t_size"],
             0x0102030405060708),
            (f"{POOL}.usage", row["usage"], host["ushort_size"], 0x0909),
            (f"{POOL}.reserved", row["reserved"], row["reserved_size"],
             bytes((i + 1) & 0xFF for i in range(row["reserved_size"]))),
            (f"{POOL}.reserved1", row["reserved1"], host["uchar_size"], 0x7F),
        ]
    else:
        raise ValueError(f"raw checks are not defined for {name}")

    for label, offset, size, expected in specs:
        if offset < 0 or size < 0 or offset + size > len(data):
            errors.append(f"raw {label}: bytes outside descriptor at {offset}")
            continue
        actual_bytes = data[offset:offset + size]
        if isinstance(expected, bytes):
            if actual_bytes != expected:
                index = next(
                    (i for i, (actual, wanted) in enumerate(zip(actual_bytes, expected))
                     if actual != wanted),
                    0,
                )
                actual_value = actual_bytes[index] if index < len(actual_bytes) else None
                expected_value = expected[index] if index < len(expected) else None
                errors.append(
                    f"raw {label}: byte {index}: expected {expected_value}, "
                    f"got {actual_value}"
                )
            continue
        actual = int.from_bytes(actual_bytes, sys.byteorder)
        if actual != expected:
            errors.append(
                f"raw {label}: expected {expected}, got {actual} at {offset}"
            )
    return errors


def evaluate(cxx, include, cuda_host, cuda_rows, work):
    work.mkdir(parents=True, exist_ok=True)
    probe = build_probe(cxx, include, work)
    host, rows = parse_abi(run([probe]).stdout)
    errors = compare_abi(host, rows, cuda_host, cuda_rows)

    roundtrip = build_roundtrip(cxx, include, work)
    paths = {ACCESS: work / "access.bin", POOL: work / "pool.bin"}
    result = run([roundtrip, paths[ACCESS], paths[POOL]], check=False)
    if result.returncode:
        errors.append(f"two-translation-unit consumer returned {result.returncode}")
    raw_report = {}
    for name, path in paths.items():
        if path.exists():
            data = path.read_bytes()
            errors.extend(raw_errors(data, cuda_host, cuda_rows, name))
            raw_report[name] = {
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        else:
            errors.append(f"{name}: descriptor file was not written")
            raw_report[name] = {"size": None, "sha256": None}
    return {
        "errors": errors,
        "host": host,
        "types": rows,
        "consumer_returncode": result.returncode,
        "raw": raw_report,
    }


def has_declaration(text, name):
    pattern = rf"\bstruct(?:\s+__device_builtin__)?\s+{re.escape(name)}\s*\{{"
    return re.search(pattern, text) is not None


def mutate_prefix(prefix, destination, old, new):
    shutil.copytree(prefix, destination)
    header = destination / "include/cuda-emulator/include/driver_types.h"
    text = header.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"injection site is not unique in {header}")
    header.write_text(text.replace(old, new))
    return header.parent


def format_report(host, rows):
    host_text = " ".join(f"{key}={value}" for key, value in host.items())
    type_text = " ".join(
        f"{name}(" + " ".join(f"{key}={value}" for key, value in rows[name].items()) + ")"
        for name in TYPES
    )
    return f"host({host_text}) {type_text}"


def main():
    if len(sys.argv) != 4:
        raise SystemExit(f"usage: {sys.argv[0]} PREFIX CUDA13_INCLUDE RESULTS")
    prefix, cuda_include, output = (Path(value).resolve() for value in sys.argv[1:])
    include = prefix / "include/cuda-emulator/include"
    installed_header = include / "driver_types.h"
    if not installed_header.is_file():
        raise RuntimeError(f"missing installed driver_types.h in {include}")
    if not (cuda_include / "driver_types.h").is_file() or not (cuda_include / "cuda.h").is_file():
        raise RuntimeError(f"missing CUDA headers in {cuda_include}")
    cuda_text = (cuda_include / "cuda.h").read_text()
    if "#define CUDA_VERSION 13050" not in cuda_text:
        raise RuntimeError(f"not CUDA 13.5 headers: {cuda_include}")
    if sys.byteorder != "little":
        raise RuntimeError("this fixture requires a little-endian host ABI")

    cxx = os.environ.get("CXX", "c++")
    work = output / "work"
    work.mkdir(parents=True)
    cuda_probe = build_probe(cxx, cuda_include, work / "cuda")
    cuda_host, cuda_rows = parse_abi(run([cuda_probe]).stdout)
    if cuda_host["pointer_size"] != 8 or cuda_host["size_t_size"] != 8:
        raise RuntimeError(f"this fixture requires a 64-bit host ABI: {cuda_host}")

    installed_text = installed_header.read_text()
    missing = [name for name in TYPES if not has_declaration(installed_text, name)]
    if missing:
        errors = [
            f"{name}: required declaration absent from installed driver_types.h"
            for name in missing
        ]
        print("baseline GAP: missing declarations: " + ", ".join(missing))
        print("source and relocated baseline headers are unchanged")
        report = {
            "result": "GAP",
            "gap": True,
            "gap_only": True,
            "missing_declarations": missing,
            "baseline": {
                "installed_header": str(installed_header),
                "missing_declarations": missing,
                "errors": errors,
            },
            "reference": {"host": cuda_host, "types": cuda_rows},
        }
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        print("RESULT: GAP (baseline declaration gap; not a pass)")
        print(f"evidence: {output / 'result.json'}")
        return 1

    print("baseline: all memory-pool descriptor declarations are present")
    nominal = evaluate(
        cxx, include, cuda_host, cuda_rows, work / "nominal",
    )
    print(f"functional: {format_report(nominal['host'], nominal['types'])}")
    print(f"CUDA 13.5: {format_report(cuda_host, cuda_rows)}")
    if nominal["errors"]:
        print("nominal ABI/raw mismatches:")
        for error in nominal["errors"]:
            print(f"  {error}")
    else:
        print("nominal: installed declarations match CUDA 13.5 ABI and raw round trip")

    controls = (
        (
            "pool-wrong-offset",
            "  void* win32SecurityAttributes;\n  size_t maxSize;",
            "  void* win32SecurityAttributes;\n"
            "  unsigned char injected_padding;\n  size_t maxSize;",
            (f"{POOL}.maxSize", f"raw {POOL}.maxSize"),
        ),
        (
            "access-wrong-offset",
            "  struct cudaMemLocation location;\n  enum cudaMemAccessFlags flags;",
            "  struct cudaMemLocation location;\n"
            "  unsigned char injected_padding;\n  enum cudaMemAccessFlags flags;",
            (f"{ACCESS}.flags", f"raw {ACCESS}.flags"),
        ),
    )
    control_results = []
    controls_ok = True
    for name, old, new, required in controls:
        mutated = mutate_prefix(prefix, output / f"{name}-prefix", old, new)
        result = evaluate(cxx, mutated, cuda_host, cuda_rows, work / name)
        errors = result["errors"]
        text = "\n".join(errors)
        absent = [token for token in required if token not in text]
        passed = bool(errors) and not absent
        controls_ok = controls_ok and passed
        control_results.append({
            "name": name,
            "passed": passed,
            "required": list(required),
            "errors": errors,
            "consumer_returncode": result["consumer_returncode"],
            "raw": result["raw"],
        })
        if passed:
            print(f"{name} control: rejected ({next(error for error in errors if required[0] in error)})")
        else:
            print(f"{name} control: NOT rejected for the required reason")
            for error in errors:
                print(f"  {error}")

    result = "PASS" if not nominal["errors"] and controls_ok else "FAIL"
    report = {
        "result": result,
        "gap": False,
        "gap_only": False,
        "missing_declarations": [],
        "functional_prefix": "installed",
        "baseline": {
            "installed_header": str(installed_header),
            "missing_declarations": [],
            "errors": [],
        },
        "reference": {"host": cuda_host, "types": cuda_rows},
        "nominal": nominal,
        "controls": control_results,
    }
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    suffix = "" if result == "PASS" else " (ABI, raw, or control failure)"
    print(f"RESULT: {result}{suffix}")
    print(f"evidence: {output / 'result.json'}")
    return 0 if result == "PASS" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
