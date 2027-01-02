## Hardware Evidence Submission

- **Challenge Issue / Comment ID:** # / `<COMMENT_ID>`
- **Kernel ID:** `block_sum`
- **Target Architecture:** `sm_`
- **Physical GPU Model:** 
- **CUDA Toolkit / Driver Version:** 
- **Expected Verdict:** (`AGREES` / `DISAGREES`)

### Checklist

- [ ] Bundle was generated with `tools/hw_evidence_harness.py run --mode gpu --comment-id <ID>` from a clean checkout of `main`.
- [ ] Bundle path is `evidence/hardware/<kernel_id>/<target_arch>/<github-handle>-<id>/` and PR targets `main` touching only the new bundle directory.
- [ ] `receipt.json.sig` was signed with an **SSH Signing Key** registered on my GitHub account (`namespace = cuda-emulator-hw-evidence/2`).
- [ ] Local verification succeeded: `python3 tools/hw_evidence_verify.py --scan evidence/hardware --base-scan /tmp/cuda-emulator-main/evidence/hardware --require-real-gpu`.
- [ ] `nvidia_smi_q.txt` is redacted (no GPU serial number or running process list) and no secrets, private keys, or unrelated files are included.
