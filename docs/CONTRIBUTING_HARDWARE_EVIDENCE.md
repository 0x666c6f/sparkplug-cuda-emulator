# Contributing Hardware Validation Evidence

External contributors with real NVIDIA GPUs can submit cryptographically signed, challenge-bound validation bundles for registered kernels. On pull requests to `main`, CI builds and runs the real C++ `cuda-emulator` on free CPU runners to verify every bundle under `evidence/hardware/<kernel_id>/<target_arch>/<github-handle>-<id>/` and report whether hardware `AGREES` or `DISAGREES`.

Before submitting, read the [Hardware Evidence Threat Model](HARDWARE_EVIDENCE_THREAT_MODEL.md).

## Silicon Architecture Rule

Validate `sm_XX` only on physical silicon of that architecture:
- `sm_80`: Ampere datacenter GPUs (A100, GA100 / CMP 170HX)
- `sm_90` / `sm_90a`: Hopper GPUs (H100, H200)
- `sm_100` / `sm_100a`: Blackwell datacenter GPUs (B100, B200, GB200)
- `sm_121` / `sm_121a`: NVIDIA GB10 (e.g., DGX Spark)

## Prerequisites

- Linux with NVIDIA GPU driver, `nvidia-smi`, `nvcc`, `ptxas`, and `cuobjdump` in `PATH`
- Python 3.10+
- OpenSSH (`ssh-keygen`) with an **Ed25519 or ECDSA (P-256 / P-384 / P-521) SSH Signing Key** registered under GitHub Settings -> SSH and GPG keys -> **Signing Keys** (authentication-only keys on `github.com/<user>.keys` are rejected). Sign receipts locally off shared/rented GPU hosts (avoid forwarded `ssh-agent`).

## Privacy Note

`tools/hw_evidence_harness.py` automatically redacts `nvidia-smi -q` output before writing `nvidia_smi_q.txt`: **GPU serial numbers and running process lists (PIDs/paths) are stripped**, keeping only driver version, bus ID, product name, product architecture, GPU UUID, and VBIOS version. Debug flags such as `-lineinfo` are disallowed so local filesystem paths are not embedded in PTX.

## Step-by-Step Contributor Flow

### 1. Request a fresh challenge

Open an issue using the **Hardware Validation Challenge Request** template specifying `kernel_id`, `target_arch`, and your GPU model.

The maintainer will reply with a fenced `json` block (``` or `~~~`) containing your recipient-bound `challenge.json`.
1. Save that JSON block **verbatim** to `/tmp/challenge.json` (do not edit any field).
2. Note the numeric **comment ID** from the maintainer comment's URL (`#issuecomment-<COMMENT_ID>`).
3. Submit your PR before `challenge.expires_at` (CI enforces live UTC expiry for all new bundles).

### 2. Run the maintainer-owned harness on your GPU

From a clean checkout of `main` (commit or stash any prior bundle before running a second time, or pass `--allow-dirty` only for local testing):

```sh
python3 tools/hw_evidence_harness.py run \
  --challenge /tmp/challenge.json \
  --comment-id <COMMENT_ID> \
  --out-dir evidence/hardware/block_sum/sm_80/<your-github-handle>-01 \
  --contributor <your-github-handle> \
  --mode gpu \
  --device 0
```

Notes:
- To pass custom optimization flags, use `=` syntax: `--nvcc-flags=-O3` (otherwise `argparse` treats `-O3` as a separate option). Default is `-O2`, which matches the pinned canonical cubins in `tools/hw_evidence/canonical_cubins.json`.
- The harness compiles the kernel source to `kernel.ptx` (`nvcc -ptx`), assembles **that exact PTX** to `kernel.cubin` (`ptxas`) with the same `-O` level, disassembles with `cuobjdump -sass`, loads `kernel.cubin` via `cuModuleLoadDataEx` with its exact mangled symbol (`_Z9block_sumPKjPj`), queries `nvidia-smi -q -i <gpu-uuid>` (redacting serial numbers and processes), and emits `manifest.json`, `batches.json` (including raw output hex for small outputs), and `receipt.json`.

### 3. Sign the receipt with your GitHub SSH Signing Key

```sh
python3 tools/hw_evidence_harness.py sign \
  evidence/hardware/block_sum/sm_80/<your-github-handle>-01 \
  --key ~/.ssh/id_ed25519
```

### 4. Verify locally before opening a PR

Check out the current `main` in a separate temporary worktree and pass it with `--base-scan`. This checks the directory layout (`<kernel_id>/<target_arch>/<handle>-<id>`) and applies live expiry only to new bundles, so older merged bundles do not fail your local check:

```sh
git fetch origin main
git worktree add --detach /tmp/cuda-emulator-main origin/main
python3 tools/hw_evidence_verify.py \
  --scan evidence/hardware \
  --base-scan /tmp/cuda-emulator-main/evidence/hardware \
  --require-real-gpu
git worktree remove /tmp/cuda-emulator-main
```

This runs with online GitHub signing-key, challenge-comment, and live-expiry verification enabled by default. Without `--emulator-bin`, local verification uses the Python reference evaluator; CI always builds and runs the compiled C++ `emu_runner`.

Verdicts:
- `AGREES` (exit 0): valid bundle, all batch outputs match the CPU evaluator bit-for-bit.
- `DISAGREES` (exit 10): valid bundle, but one or more batches differ from the CPU evaluator (please still open the PR — genuine hardware disagreements are high-value bug reports, and `batches.json` includes the raw hex outputs for diagnosis!).
- `INVALID` (exit 1): malformed, tampered, expired, or failed signature/challenge/layout check.

### 5. Open a Pull Request

Commit **only** your bundle directory under `evidence/hardware/<kernel_id>/<target_arch>/<your-github-handle>-<id>/` on a new branch from up-to-date `main` and open a PR targeting `main` using the **Hardware Evidence Submission** template. Do not add other files under `evidence/hardware/` or modify/delete existing bundles.

## Maintainer Flow: Issuing a Challenge

Each challenge must have a **globally unique `challenge_id`** (never reused across contributors or issues), must be posted as its **own comment** (one challenge per comment), and must be posted **within 1 hour** of `issued_at` inside a fenced ```json``` (or `~~~json`) block:

```sh
python3 tools/hw_evidence_harness.py challenge \
  --challenge-id gh-<ISSUE_NUM>-<HANDLE>-01 \
  --kernel block_sum \
  --arch sm_90a \
  --recipient <HANDLE> \
  --issue-number <ISSUE_NUM> \
  --valid-days 7
```

## Maintainer Flow: Recording a Merged Bundle

Example for a merged bundle named `alice-01`; replace the directory with the bundle you just merged.

Record each evidence bundle **immediately after its PR is merged**, before the contributor rotates a signing key, renames the account, or the challenge comment is removed. Recorded bundles are verified against the recorded identity instead of live GitHub data.

```sh
git fetch origin main
git switch -c record-alice-01 origin/main
python3 tools/hw_evidence_verify.py \
  --record-bundle evidence/hardware/block_sum/sm_90a/alice-01
python3 tools/hw_evidence_verify.py --validate-registry
git add tools/hw_evidence/accepted_bundles.json
git commit -S -m "Record merged hardware evidence bundle"
```

The command refuses bundles that are not byte-identical to `origin/main`, verifies the bundle online (signature, GitHub account, challenge comment, artifacts, and outputs), and writes the registry only if every requested bundle passes. Repeat `--record-bundle` to record several bundles in one atomic update. Open a PR to `main` containing only `tools/hw_evidence/accepted_bundles.json` and merge it. The same validation runs on every CI verification: unknown fields, missing fields, wrong types, or inconsistent redeemed-challenge entries make the check fail. Do not edit or delete existing records.

## Self-Test Mode (No GPU Required)

```sh
python3 tools/hw_evidence_harness.py challenge \
  --challenge-id selftest-local-01 \
  --kernel block_sum \
  --arch sm_80 \
  --recipient selftest-user \
  --source self-test \
  --out /tmp/selftest-challenge.json

python3 tools/hw_evidence_harness.py run \
  --challenge /tmp/selftest-challenge.json \
  --out-dir /tmp/selftest-bundle \
  --contributor selftest-user \
  --mode self-test

ssh-keygen -t ed25519 -N "" -f /tmp/selftest_key -q
python3 tools/hw_evidence_harness.py sign /tmp/selftest-bundle --key /tmp/selftest_key
echo "selftest-user namespaces=\"cuda-emulator-hw-evidence/2\" $(cat /tmp/selftest_key.pub)" > /tmp/selftest_signers
python3 tools/hw_evidence_verify.py /tmp/selftest-bundle \
  --allowed-signers /tmp/selftest_signers \
  --allow-self-test \
  --offline-no-github \
  --no-live-expiry
```
