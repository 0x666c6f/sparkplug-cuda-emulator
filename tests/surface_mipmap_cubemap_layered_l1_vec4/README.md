# SPDX-License-Identifier: Apache-2.0
# Standalone GB10 job 756 Level-1 uint4 layered cubemap replay fixture

Replays the Spark A GB10 capture (NVIDIA GB10, CC 12.1, `gpuq` gate job 756) of
a 16-byte vector (`uint4`) layered cubemap subresource write on Level 1 (`2x2x12`)
of a two-level, two-cube layered cubemap mipmap (`4x4x12` + `2x2x12`,
`cudaArrayCubemap | cudaArrayLayered | cudaArraySurfaceLoadStore`) against a
relocated installation of `cuda_emulator::cuda_emulator`.

## What this fixture verifies

- **Snapshot byte parity (7,680/7,680 bytes; two 3,840-byte snapshots):**
  Replays both the initial 960-lane-word snapshot (`SHA-256
  c164daf051226c9cf8a0984fa721cd3699f5803740edb4efbbca5b89405cba29`) and the
  post-write 960-lane-word snapshot (`SHA-256
  691f3c27e994b585de585ead7e8bfdbc77e89f95325f180a36f3cba81febcb5d`; combined
  `SHA-256 f94c17b55b92afacaabff09c1693a9c24f5a77348a460fa80ad22d0cc715af08`)
  against the retained GB10 job 756 binaries, plus pre/post
  `surfCubemapLayeredread<uint4>` observations and explicit adjacent-layer guard
  checks (`lf=9` and `lf=11`).
- **Wrong-subresource controls:** Both `--wrong-layer` (clobbering adjacent
  guard `lf=9`) and `--wrong-level` (clobbering `level=0 lf=10`) must be
  rejected with all 4/4 exact 4-lane diffs matching the recorded GB10 job 756
  controls.

## Separation of GB10 API/resource statuses from CPU staged surface I/O

On GB10 (`capture.cu`, job 756), all 18 public CUDA 13.5 runtime calls returned
`cudaSuccess (0)`, including `cudaArrayGetInfo` (`4x4x12`/`2x2x12`,
`channel=(32,32,32,32,kind=1)`, `flags=0x7`) and `cudaCreateSurfaceObject`,
`cudaGetSurfaceObjectResourceDesc`, and `cudaDestroySurfaceObject` on level 1
(`captures/job756_api_statuses.txt`). The installed CPU consumer stages the
selected extracted level through `cudaMemcpy3D` into
`emu::Surface(cudaSurfaceTypeCubemapLayered, ...)` while `check.py` validates
the retained GB10 API/resource status records separately from the 7,680-byte
snapshot replay.

## Tests

Four literal tests. `surface_mipmap_cubemap_layered_l1_vec4_read` and `surface_mipmap_cubemap_layered_l1_vec4_write` run the consumer built in the build tree; `surface_mipmap_cubemap_layered_l1_vec4_read_installed` and `surface_mipmap_cubemap_layered_l1_vec4_write_installed` build the same consumer against a relocated installed package. The read part compares the surface read observations with GB10 job 756; the write part compares every snapshot byte after the writes and the wrong-target controls. `capture.cu` is byte for byte the source that GB10 job 756 ran.
