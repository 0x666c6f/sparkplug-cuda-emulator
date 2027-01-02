# Hardware Validation Evidence Bundles

This directory stores signed hardware validation bundles submitted by contributors and verified by CI (`.github/workflows/hardware-evidence.yml`).

## Layout

```text
evidence/hardware/
  README.md
  examples/
    self-test-allowed-signers          # Disposable test key ONLY for CI self-test example
    block_sum-self-test/               # Clearly-labeled CPU self-test example (NOT real GPU evidence)
  <kernel_id>/
    <target_arch>/
      <github-handle>-<submission-id>/ # Contributor real-GPU bundle
        challenge.json
        manifest.json
        batches.json
        device_props.json
        nvidia_smi_q.txt               # Redacted (serial number & process list stripped)
        cuobjdump_sass.txt
        kernel.ptx
        kernel.cubin
        receipt.json
        receipt.json.sig
```

- Bundles under `examples/` are CPU-only self-tests (`mode = "self-test"`, `is_real_gpu = false`) used to verify the protocol tooling in CI. They carry **zero** hardware trust.
- Real contributor submissions live under `evidence/hardware/<kernel_id>/<target_arch>/<github-handle>-<id>/` and must use `mode = "gpu"`.
- Unknown files (including `.gitattributes` or pin files), empty directories, symlinks, and unauthorized deletions/modifications of merged bundles are rejected by CI. Maintainer-owned cubin pins and accepted-bundle records live under `tools/hw_evidence/`.

See [docs/CONTRIBUTING_HARDWARE_EVIDENCE.md](../../docs/CONTRIBUTING_HARDWARE_EVIDENCE.md) and [docs/HARDWARE_EVIDENCE_THREAT_MODEL.md](../../docs/HARDWARE_EVIDENCE_THREAT_MODEL.md).
