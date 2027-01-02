# SPDX-License-Identifier: Apache-2.0
# Standalone GB10 job 779 3-level 1D uint2 mipmap surface replay fixture

Replays the Spark A GB10 capture (NVIDIA GB10, CC 12.1, `gpuq` gate job 779) of
a 3-level non-layered 1D `uint2` mipmapped surface (`16 + 8 + 4 = 28` texels =
224 bytes, `cudaArraySurfaceLoadStore`) against a relocated installation of
`cuda_emulator::cuda_emulator`.

## What this fixture verifies

- **Snapshot byte parity (448/448 bytes; two 224-byte snapshots):** Replays
  both the initial 224-byte snapshot (`SHA-256
  cf9c520e43a1a13a7a327c2c7ec6ca620eb1238cd3d56eea2b9e173d354fdba1`) and the
  post-write 224-byte snapshot (`SHA-256
  364454ac0f63aac7399ebf78ba294501f9ac16ac9d26b66623bf44f3e0f33011`; combined
  `SHA-256 670e97f63619045e3b853f3c1b55f958d5126693618e3d890dc0e495a6c018d2`)
  against the retained GB10 job 779 binaries, plus `surf1Dread<uint2>` pre/post
  and `Zero`/`Clamp` OOB reads and explicit untouched Level 0 (`128 B`) and
  Level 2 (`32 B`) preservation checks.
- **Wrong-level control:** `--wrong-level` (redirecting `x = 3` from Level 1 to
  Level 2) must be rejected with both exact 2-lane diffs matching the recorded
  GB10 job 779 control.

## Separation of GB10 API/resource statuses from CPU staged surface I/O

On GB10 (`capture.cu`, job 779), all 23 public CUDA 13.5 runtime calls returned
`cudaSuccess (0)`, including `cudaArrayGetInfo` (`16x0x0`/`8x0x0`/`4x0x0`,
`channel=(32,32,0,0,kind=1)`, `flags=0x2`) and `cudaCreateSurfaceObject`,
`cudaGetSurfaceObjectResourceDesc`, and `cudaDestroySurfaceObject` on level 1
(`captures/job779_api_statuses.txt`). The installed CPU consumer stages the
selected extracted level through `cudaMemcpy3D` into
`emu::Surface(cudaSurfaceType1D, ...)` while `check.py` validates the retained
GB10 API/resource status records separately from the 448-byte snapshot replay.

## Tests

Four literal tests. `surface_mipmap_1d_read` and `surface_mipmap_1d_write` run the consumer built in the build tree; `surface_mipmap_1d_read_installed` and `surface_mipmap_1d_write_installed` build the same consumer against a relocated installed package. The read part compares the surface read observations with GB10 job 779; the write part compares every snapshot byte after the writes and the wrong-target controls. `capture.cu` is byte for byte the source that GB10 job 779 ran.
