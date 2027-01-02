#!/usr/bin/env python3
"""Maintainer-owned harness for generating cuda-emulator hardware validation bundles."""

from __future__ import annotations

import argparse
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT_DEFAULT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_DEFAULT))

from tools.hw_evidence import MAINTAINER_LOGIN, SCHEMA_VERSION, SIGNING_NAMESPACE
from tools.hw_evidence.common import (
    CANONICAL_ARTIFACT_FILES,
    CHALLENGE_ID_RE,
    KERNELS,
    LOGIN_RE,
    MAX_CHALLENGE_LIFETIME_DAYS,
    MAX_OUTPUT_HEX_BYTES,
    NONCE_HEX_RE,
    SAFE_BUILD_FLAG_RE,
    SELF_TEST_SENTINEL,
    canonical_json_bytes,
    compute_expected_batches,
    derive_challenge_seed,
    format_redacted_nvidia_smi_q,
    load_json_strict,
    need,
    parse_nvidia_smi_q,
    parse_target_arch,
    sha256_bytes,
    sha256_file,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_head_commit(repo_root: Path) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def check_git_clean(repo_root: Path) -> None:
    res = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    need(res.stdout.strip() == "", "git working tree is dirty; commit/stash changes or pass --allow-dirty")


def detect_cuda_toolkit_version() -> str:
    res = subprocess.run(["nvcc", "--version"], check=True, capture_output=True, text=True)
    m = re.search(r"release\s+([0-9]+\.[0-9]+),\s+V([0-9.]+)", res.stdout)
    if m:
        return m.group(2)
    m2 = re.search(r"release\s+([0-9]+\.[0-9]+)", res.stdout)
    return m2.group(1) if m2 else "unknown"


def cmd_challenge(args: argparse.Namespace) -> int:
    need(args.kernel in KERNELS, f"unknown kernel: {args.kernel}")
    need(CHALLENGE_ID_RE.fullmatch(args.challenge_id) is not None, f"invalid challenge_id: {args.challenge_id!r}")
    need(LOGIN_RE.fullmatch(args.recipient) is not None, f"invalid recipient login: {args.recipient!r}")
    need(LOGIN_RE.fullmatch(args.issued_by) is not None, f"invalid issued_by login: {args.issued_by!r}")
    need(1 <= args.valid_days <= MAX_CHALLENGE_LIFETIME_DAYS, f"valid_days must be in [1, {MAX_CHALLENGE_LIFETIME_DAYS}]")
    parse_target_arch(args.arch)
    nonce = (args.nonce or secrets.token_hex(32)).lower()
    need(NONCE_HEX_RE.fullmatch(nonce) is not None, "nonce must be 32..128 lowercase hex chars")
    now = utc_now()
    expires = now + timedelta(days=args.valid_days)
    seed_hex = derive_challenge_seed(
        challenge_id=args.challenge_id,
        kernel_id=args.kernel,
        target_arch=args.arch,
        recipient=args.recipient.lower(),
        nonce=nonce,
    )

    challenge: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "challenge_id": args.challenge_id,
        "source": args.source,
        "issued_by": args.issued_by.lower(),
        "recipient": args.recipient.lower(),
        "issued_at": iso_utc(now),
        "expires_at": iso_utc(expires),
        "kernel_id": args.kernel,
        "target_arch": args.arch,
        "nonce": nonce,
        "seed_hex": seed_hex,
    }
    if args.issue_number is not None:
        challenge["issue_number"] = args.issue_number

    data = canonical_json_bytes(challenge)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(data)
        print(f"Wrote challenge to {out_path} (seed_hex={seed_hex})")
    else:
        sys.stdout.buffer.write(data)
    return 0


def run_emulator_bin(emu_bin: Path, kernel_id: str, seed_hex: str, batches: int) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="hw-emu-") as td:
        tmp = Path(td)
        subprocess.run(
            [str(emu_bin), "--kernel", kernel_id, "--seed", seed_hex, "--batches", str(batches), "--out-dir", str(tmp)],
            check=True,
            timeout=60,
        )
        results: list[dict[str, Any]] = []
        for idx in range(batches):
            bf = tmp / f"batch_{idx:04d}.bin"
            raw = bf.read_bytes()
            row: dict[str, Any] = {
                "batch_index": idx,
                "output_bytes": len(raw),
                "output_sha256": sha256_bytes(raw),
            }
            if len(raw) <= MAX_OUTPUT_HEX_BYTES:
                row["output_hex"] = raw.hex()
            results.append(row)
        return results


def cmd_run(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve()
    challenge_path = Path(args.challenge).resolve()
    challenge = load_json_strict(challenge_path, "challenge.json")

    kernel_id = challenge["kernel_id"]
    target_arch = challenge["target_arch"]
    seed_hex = challenge["seed_hex"]
    need(kernel_id in KERNELS, f"unknown kernel_id in challenge: {kernel_id}")
    spec = KERNELS[kernel_id]
    source_rel = spec["source_path"]
    source_path = repo_root / source_rel
    need(source_path.is_file(), f"kernel source not found: {source_path}")

    mode = args.mode
    is_real_gpu = mode == "gpu"
    if is_real_gpu:
        need(args.comment_id is not None and args.comment_id > 0,
             "gpu mode requires --comment-id <github_issue_comment_id>")
        if not args.allow_dirty:
            check_git_clean(repo_root)

    batches_count = args.batches or spec["default_batches"]
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    challenge_out = out_dir / "challenge.json"
    challenge_out.write_bytes(canonical_json_bytes(challenge))

    emulator_commit = args.emulator_commit or git_head_commit(repo_root)
    artifacts: dict[str, dict[str, str]] = {}
    optional_artifacts: dict[str, dict[str, str]] = {}

    if mode == "self-test":
        major, minor, _ = parse_target_arch(target_arch)
        ptx_bytes = (
            f"// {SELF_TEST_SENTINEL}\n"
            f".version 8.5\n.target {target_arch}\n.address_size 64\n"
            f".visible .entry {spec['symbol']}() {{ ret; }}\n"
        ).encode("utf-8")
        cubin_bytes = f"{SELF_TEST_SENTINEL}:{kernel_id}:{target_arch}\n".encode("utf-8")
        sass_text = (
            f"// {SELF_TEST_SENTINEL}\n"
            "Fatbin elf code:\n================\n"
            f"arch = sm_{major}{minor}\n"
            "code version = [1,7]\n"
            f"\tcode for sm_{major}{minor}\n"
            f"\t\tFunction : {spec['symbol']}\n"
            "        /*0000*/                   EXIT ;\n"
        )
        smi_text = (
            f"# {SELF_TEST_SENTINEL}\n"
            "Driver Version                            : 000.00.00-selftest\n"
            "Attached GPUs                             : 1\n"
            "GPU 00000000:00:00.0\n"
            f"    Product Name                          : {SELF_TEST_SENTINEL} Virtual CPU\n"
            "    Product Architecture                  : Self-Test\n"
            "    GPU UUID                              : GPU-00000000-0000-0000-0000-000000000000\n"
            "    VBIOS Version                         : 00.00.00.00.00\n"
        )
        device_props = {
            "device_index": 0,
            "name": f"{SELF_TEST_SENTINEL} Virtual CPU",
            "uuid": "GPU-00000000-0000-0000-0000-000000000000",
            "major": major,
            "minor": minor,
            "multi_processor_count": 0,
            "total_global_mem": 0,
            "shared_mem_per_block": 0,
            "warp_size": 32,
            "pci_bus_id": 0,
            "pci_device_id": 0,
            "cuda_driver_version": 0,
            "cuda_runtime_version": 0,
        }
        (out_dir / "kernel.ptx").write_bytes(ptx_bytes)
        (out_dir / "kernel.cubin").write_bytes(cubin_bytes)
        (out_dir / "cuobjdump_sass.txt").write_text(sass_text, encoding="utf-8")
        (out_dir / "nvidia_smi_q.txt").write_text(smi_text, encoding="utf-8")
        (out_dir / "device_props.json").write_bytes(canonical_json_bytes(device_props))

        if args.emulator_bin:
            batch_rows = run_emulator_bin(Path(args.emulator_bin), kernel_id, seed_hex, batches_count)
        else:
            batch_rows = compute_expected_batches(kernel_id, seed_hex, batches_count)
        for row in batch_rows:
            row["elapsed_ms"] = 0.0

        cuda_toolkit_version = "self-test-cpu"
        build_flags = [f"-arch={target_arch}", "self-test"]
        hardware = {
            "product_name": device_props["name"],
            "gpu_uuid": device_props["uuid"],
            "vbios_version": "00.00.00.00.00",
            "driver_version": "000.00.00-selftest",
        }
    else:
        need(shutil.which("nvcc") is not None, "nvcc not found in PATH")
        need(shutil.which("ptxas") is not None, "ptxas not found in PATH")
        need(shutil.which("cuobjdump") is not None, "cuobjdump not found in PATH")
        need(shutil.which("nvidia-smi") is not None, "nvidia-smi not found in PATH")

        cuda_toolkit_version = detect_cuda_toolkit_version()
        nvcc_extra = args.nvcc_flags.split() if args.nvcc_flags else ["-O2"]
        for flag in nvcc_extra:
            need(SAFE_BUILD_FLAG_RE.fullmatch(flag) is not None, f"disallowed build flag: {flag!r}")
            need(not flag.startswith("-arch="), "do not pass -arch= inside --nvcc-flags; it is derived from challenge.target_arch")

        ptx_out = out_dir / "kernel.ptx"
        cubin_out = out_dir / "kernel.cubin"

        # Single pipeline: source -> PTX via nvcc, then THAT exact PTX -> cubin via ptxas
        # with matching optimization level.
        ptx_cmd = ["nvcc", "-ptx", f"-arch={target_arch}", *nvcc_extra, str(source_path), "-o", str(ptx_out)]
        subprocess.run(ptx_cmd, check=True)
        opt_flags = [f for f in nvcc_extra if re.fullmatch(r"-O[0-3]", f)]
        ptxas_cmd = ["ptxas", f"-arch={target_arch}", *opt_flags, str(ptx_out), "-o", str(cubin_out)]
        subprocess.run(ptxas_cmd, check=True)

        sass_res = subprocess.run(
            ["cuobjdump", "-sass", str(cubin_out)],
            check=True,
            capture_output=True,
            text=True,
        )
        (out_dir / "cuobjdump_sass.txt").write_text(sass_res.stdout, encoding="utf-8")

        runner_src = repo_root / "tools" / "hw_evidence" / "gpu_runner.cu"
        with tempfile.TemporaryDirectory(prefix="hw-gpu-runner-") as td:
            tmp = Path(td)
            runner_bin = tmp / "gpu_runner"
            subprocess.run(
                ["nvcc", "-O2", "-std=c++17", str(runner_src), "-lcuda", "-o", str(runner_bin)],
                check=True,
            )
            run_cmd = [
                str(runner_bin),
                "--cubin", str(cubin_out),
                "--symbol", spec["symbol"],
                "--seed", seed_hex,
                "--batches", str(batches_count),
                "--blocks", str(spec["grid"][0]),
                "--threads", str(spec["block"][0]),
                "--shared-bytes", str(spec["shared_bytes"]),
                "--device", str(args.device),
                "--out-dir", str(tmp),
            ]
            subprocess.run(run_cmd, check=True)

            shutil.copyfile(tmp / "device_props.json", out_dir / "device_props.json")
            dev_props = load_json_strict(out_dir / "device_props.json", "device_props.json")
            gpu_uuid = dev_props["uuid"]

            # Query nvidia-smi by exact GPU UUID and redact sensitive host fields
            # (serial number, running process list/PIDs/paths) before writing to the bundle.
            smi_res = subprocess.run(
                ["nvidia-smi", "-q", "-i", gpu_uuid],
                check=True,
                capture_output=True,
                text=True,
            )
            redacted_smi = format_redacted_nvidia_smi_q(smi_res.stdout)
            (out_dir / "nvidia_smi_q.txt").write_text(redacted_smi, encoding="utf-8")
            smi_parsed = parse_nvidia_smi_q(redacted_smi)
            need(len(smi_parsed["gpus"]) == 1, f"expected 1 GPU block from nvidia-smi -q -i {gpu_uuid}")
            smi_gpu = smi_parsed["gpus"][0]

            timings: dict[int, float] = {}
            for line in (tmp / "gpu_timings.tsv").read_text(encoding="utf-8").splitlines()[1:]:
                if not line.strip():
                    continue
                b_str, ms_str = line.split("\t")
                timings[int(b_str)] = float(ms_str)

            batch_rows = []
            for idx in range(batches_count):
                bf = tmp / f"batch_{idx:04d}.bin"
                raw = bf.read_bytes()
                row: dict[str, Any] = {
                    "batch_index": idx,
                    "output_bytes": len(raw),
                    "output_sha256": sha256_bytes(raw),
                    "elapsed_ms": timings.get(idx, 0.0),
                }
                if len(raw) <= MAX_OUTPUT_HEX_BYTES:
                    row["output_hex"] = raw.hex()
                batch_rows.append(row)

            if args.with_ncu:
                need(shutil.which("ncu") is not None, "--with-ncu requested but ncu not found in PATH")
                ncu_res = subprocess.run(
                    ["ncu", "--target-processes", "all", "--launch-count", "1", *run_cmd],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                ncu_out = out_dir / "ncu_report.txt"
                ncu_out.write_text(ncu_res.stdout, encoding="utf-8")
                optional_artifacts["ncu_report"] = {
                    "path": "ncu_report.txt",
                    "sha256": sha256_file(ncu_out),
                }

        if args.cc_attestation:
            cc_src = Path(args.cc_attestation).resolve()
            load_json_strict(cc_src, "cc_attestation.json")
            cc_dst = out_dir / "cc_attestation.json"
            shutil.copyfile(cc_src, cc_dst)
            optional_artifacts["cc_attestation"] = {
                "path": "cc_attestation.json",
                "sha256": sha256_file(cc_dst),
            }

        build_flags = [f"-arch={target_arch}", *nvcc_extra]
        hardware = {
            "product_name": smi_gpu.get("product_name", "unknown"),
            "gpu_uuid": smi_gpu.get("gpu_uuid", "unknown"),
            "vbios_version": smi_gpu.get("vbios_version", "unknown"),
            "driver_version": smi_parsed.get("driver_version") or "unknown",
        }

    batches_doc = {
        "schema": SCHEMA_VERSION,
        "kernel_id": kernel_id,
        "seed_hex": seed_hex,
        "prng": "splitmix64",
        "batch_count": len(batch_rows),
        "input_dtype": spec["input_dtype"],
        "input_count": spec["input_count"],
        "output_dtype": spec["output_dtype"],
        "output_count": spec["output_count"],
        "batches": batch_rows,
    }
    batches_out = out_dir / "batches.json"
    batches_out.write_bytes(canonical_json_bytes(batches_doc))

    for key, rel in CANONICAL_ARTIFACT_FILES.items():
        artifacts[key] = {"path": rel, "sha256": sha256_file(out_dir / rel)}

    manifest: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "mode": mode,
        "is_real_gpu": is_real_gpu,
        "kernel_id": kernel_id,
        "symbol": spec["symbol"],
        "source": {
            "path": source_rel,
            "sha256": sha256_file(source_path),
        },
        "emulator_commit": emulator_commit,
        "cuda_toolkit_version": cuda_toolkit_version,
        "target_arch": target_arch,
        "build_flags": build_flags,
        "launch": {
            "grid": spec["grid"],
            "block": spec["block"],
            "shared_bytes": spec["shared_bytes"],
        },
        "hardware": hardware,
        "artifacts": artifacts,
    }
    if optional_artifacts:
        manifest["optional_artifacts"] = optional_artifacts

    manifest_out = out_dir / "manifest.json"
    manifest_out.write_bytes(canonical_json_bytes(manifest))

    receipt: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "mode": mode,
        "is_real_gpu": is_real_gpu,
        "contributor": args.contributor.lower(),
        "kernel_id": kernel_id,
        "target_arch": target_arch,
        "submitted_at": iso_utc(utc_now()),
        "challenge_comment_id": args.comment_id if is_real_gpu else None,
        "manifest_sha256": sha256_file(manifest_out),
        "challenge_sha256": sha256_file(challenge_out),
        "batches_sha256": sha256_file(batches_out),
    }
    receipt_out = out_dir / "receipt.json"
    receipt_out.write_bytes(canonical_json_bytes(receipt))

    print(f"Generated {mode} bundle at {out_dir}")
    print(f"  manifest_sha256 : {receipt['manifest_sha256']}")
    print(f"  batches_sha256  : {receipt['batches_sha256']}")
    print(f"Next: sign with ssh-keygen -Y sign -f <signing-key> -n {SIGNING_NAMESPACE} {receipt_out}")
    return 0


def cmd_sign(args: argparse.Namespace) -> int:
    bundle_dir = Path(args.bundle_dir).resolve()
    receipt_path = bundle_dir / "receipt.json"
    need(receipt_path.is_file(), f"receipt.json not found in {bundle_dir}")
    key_path = Path(args.key).expanduser().resolve()
    need(key_path.is_file(), f"SSH key not found: {key_path}")
    sig_path = bundle_dir / "receipt.json.sig"
    if sig_path.exists():
        sig_path.unlink()
    subprocess.run(
        ["ssh-keygen", "-Y", "sign", "-f", str(key_path), "-n", SIGNING_NAMESPACE, str(receipt_path)],
        check=True,
    )
    print(f"Signed {receipt_path} -> {sig_path}")
    return 0


def cmd_recompute(args: argparse.Namespace) -> int:
    bundle_dir = Path(args.bundle_dir).resolve()
    challenge = load_json_strict(bundle_dir / "challenge.json", "challenge.json")
    batches = load_json_strict(bundle_dir / "batches.json", "batches.json")
    if args.emulator_bin:
        expected = run_emulator_bin(Path(args.emulator_bin), challenge["kernel_id"], challenge["seed_hex"], batches["batch_count"])
    else:
        expected = compute_expected_batches(challenge["kernel_id"], challenge["seed_hex"], batches["batch_count"])
    sys.stdout.buffer.write(canonical_json_bytes(expected))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="cuda-emulator hardware validation evidence harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("challenge", help="Generate a canonical challenge.json")
    pc.add_argument("--challenge-id", required=True)
    pc.add_argument("--kernel", required=True, choices=sorted(KERNELS))
    pc.add_argument("--arch", required=True, help="Target SM architecture, e.g. sm_80, sm_90a, sm_121a")
    pc.add_argument("--recipient", required=True, help="GitHub username of the intended contributor")
    pc.add_argument("--source", default="github-issue-comment", choices=["github-issue-comment", "self-test"])
    pc.add_argument("--issued-by", default=MAINTAINER_LOGIN)
    pc.add_argument("--nonce", help="Hex nonce (random 256-bit hex if omitted)")
    pc.add_argument("--valid-days", type=int, default=7)
    pc.add_argument("--issue-number", type=int)
    pc.add_argument("--out", help="Output path for challenge.json (stdout if omitted)")
    pc.set_defaults(func=cmd_challenge)

    pr = sub.add_parser("run", help="Run harness and emit a hardware evidence bundle")
    pr.add_argument("--challenge", required=True, help="Path to challenge.json")
    pr.add_argument("--out-dir", required=True, help="Destination bundle directory")
    pr.add_argument("--contributor", required=True, help="GitHub username of the contributor")
    pr.add_argument("--mode", required=True, choices=["gpu", "self-test"])
    pr.add_argument("--comment-id", type=int, help="GitHub issue comment ID containing the challenge JSON (required for gpu mode)")
    pr.add_argument("--batches", type=int, help="Number of batches (defaults to kernel spec)")
    pr.add_argument("--repo-root", default=str(REPO_ROOT_DEFAULT))
    pr.add_argument("--emulator-commit", help="Override 40-char git SHA (defaults to git rev-parse HEAD)")
    pr.add_argument("--emulator-bin", help="Optional compiled emu_runner binary for self-test mode")
    pr.add_argument("--device", type=int, default=0, help="CUDA device index (gpu mode)")
    pr.add_argument("--nvcc-flags", default="-O2", help="Extra nvcc flags (gpu mode; use --nvcc-flags=-O3)")
    pr.add_argument("--with-ncu", action="store_true", help="Capture optional Nsight Compute report")
    pr.add_argument("--cc-attestation", help="Optional NVIDIA CC attestation JSON file to include")
    pr.add_argument("--allow-dirty", action="store_true", help="Allow running from a dirty git checkout")
    pr.set_defaults(func=cmd_run)

    ps = sub.add_parser("sign", help="Sign receipt.json using ssh-keygen -Y sign")
    ps.add_argument("bundle_dir")
    ps.add_argument("--key", required=True, help="Path to SSH signing private key")
    ps.set_defaults(func=cmd_sign)

    pre = sub.add_parser("recompute", help="Recompute expected batch fingerprints on CPU")
    pre.add_argument("bundle_dir")
    pre.add_argument("--emulator-bin", help="Optional compiled emu_runner binary")
    pre.set_defaults(func=cmd_recompute)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
