# Surface extents as a GB10 reports them

`emu::surface::extent` (emu/surface.h) gives the width, height and depth of a surface object as `suq.width`,
`suq.height` and `suq.depth` of PTX give them on a GB10. It is the engine side of those queries; wiring them into the
PTX translator belongs to the lane that owns it.

[capture.cu](capture.cu) asked nine surfaces on a GB10 (gpuq gate job 2502, driver 580.196.07,
`nvcc -std=c++17 -arch=sm_121a capture.cu`); [gb10_results.txt](gb10_results.txt) holds the answers:

- The width counts elements, for 4- and 16-byte elements alike.
- An axis that the kind lacks reports 0: height and depth of 1D, depth of 2D.
- A 1D layered surface reports its layers as the height.
- A 2D layered surface reports its layers as the depth; a cubemap 6, two layers of cubemaps 12.

`surface_extent_width_installed`, `_height_installed` and `_depth_installed` each compare one axis of all nine
surfaces from a relocated installed package with the GB10, reject the other two axes in its place, and check that an
expired surface object stops with `invalid or expired surface object`.

The same job also showed that `suq.array_size`, `.channel_order`, `.channel_data_type` and `.memory_layout`, which
`ptxas` 13.5 takes, make a GB10 refuse to load the whole module (`cudaErrorNotSupported`, 801).
