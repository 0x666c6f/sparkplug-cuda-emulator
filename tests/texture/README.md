# Texture objects

`emu/texture.cpp` reads CUDA arrays through texture objects as a GB10 does. Here an unchanged CUDA program, `capture.cu`,
makes 3,408 textures and reads each at 64 to 1,536 places. The GB10 ran it as nvcc's program, and its digests are in `golden.txt`. CTest
runs the same file on the emulator (`emulator.cpp` has the launch that the emulator lacks). Every digest must be equal.

| Cases of [cases.h](cases.h) | What they read |
|---|---|
| 0 to 2943 | Drawn at random: all 23 functions; 8, 16 and 32-bit integers, FP16 and FP32 with 1, 2 and 4 channels; all addressing and filter modes, normalized or not; layers; mipmaps with bias and clamps; borders; sRGB; seamless cubemaps, a third of the directions on edges and corners; coordinates in, at and far beyond the edges, NaN, infinities, subnormals |
| 2944 to 3135 | Coordinates at the steps of the weights and of the texel edges |
| 3136 to 3183 | Texels that are NaN, infinite, subnormal, signed zero or nearly overflow |
| 3184 to 3207 | Results as vectors of narrow types |
| 3208 to 3215 | Descriptions for which `cudaCreateTextureObject` must give the same error as CUDA |
| 3216 to 3311 | Floats and sRGB codes with exponents far apart, in volumes and between mipmap levels |
| 3312 to 3407 | Derivatives, over levels that show their number |

`check.py` also changes one digit of a digest and wants that to be noticed. The digests are those of one GB10 with driver and compiler of
CUDA 13.5. While the rules were worked out, 15 million more reads were compared without a difference. They are not in the tree.

## maxAnisotropy

`aniso.cu` makes every texture object with 24 values of `maxAnisotropy`: 0 to 17, 24, 32, 1000, 2^31 - 1, 2^31 and 2^32 - 1. Its 6,048 lines
in `aniso.txt` were the same in two runs on the GB10. A value that is refused, one that is cut to a largest one, and one that changes
nothing would give other lines, so `check.py aniso` also compares the values with each other, and with three made-up outcomes that must not pass:

- `cudaCreateTextureObject` takes every value, for every resource and filter. `cudaGetTextureObjectTextureDesc` gives it back as it was.
- A value is cut to 1, 2, 4, 6, 8, 10, 12 or 16. All values from 16 on read alike, also those with the highest bit set.
- `tex1DGrad`, `tex2DGrad`, `tex2DLayeredGrad` and the derivatives of cubemaps take that many samples at most, with either filter. For a
  footprint of L x 1 texels they are an even number, one texel apart around the middle, of 1/L each, and the outer two get the rest.
  This does not need mipmap levels: plain arrays and pitched memory have it too, also with coordinates in texels.
- `tex3DGrad` and `tex1DLayeredGrad` take one sample.
- Every read that names a level or takes one sample from derivatives has a steeper step between two levels, unless
  `disableTrilinearOptimization` is set: 3/2 times for 2 and 3, 7/4 times for 4 to 7, twice from 8 on. The guide does not say so.

The emulator gives the GB10's bits in 5,212 lines. The other 836 are reads that may take several samples and that it does not have: it does each
in a process of its own, which must stop with the name of what is missing. `check.py` counts the two apart, and holds the GB10's outcomes of both to the
rules above.

### Which reads with several samples are there

`tex2DGrad`, `tex2DLayeredGrad`, `texCubemapGrad` and `texCubemapLayeredGrad` with `maxAnisotropy` over 1, from arrays, mipmapped arrays and, for planes, pitched
memory, with:

- normalized coordinates, or in planes any without a resource view ([texture_aniso_texels](../texture_aniso_texels/README.md)), and any address mode on each axis of a plane; on a cube clamp on all three, with and without `seamlessCubemap`;
- texels of one, two and four channels ([texture_aniso_channels](../texture_aniso_channels/README.md)): normalized integers of 8 and 16 bits, sRGB, FP16 and FP32;
- either filter, between texels and between levels, any value of `maxAnisotropy`, and `disableTrilinearOptimization`;
- any level bias, and any lowest and highest level: [texture_aniso_level](../texture_aniso_level/README.md);
- sides up to 8,192, and derivatives that are zero or normal numbers.

All else stops with "a gradient read with maxAnisotropy over 1 is not there". `aniso_bounds.cpp` tries 20 such reads, each one step away from a read
that is there, and 28 on the near side. `check.py` runs the captures of the next sections through the texture calls, except `tex1DGrad`.

`aniso_mixed.cu` mixes all of the above: 640 lines of 512 reads in `aniso_mixed.txt`, the same in two runs on the GB10, with coordinates up to 1e30, NaN and
infinite, nine sizes, and footprints from nothing to far over the texture. It showed one rule more: the area of a footprint ends at the last number of ten digits under
2^32 square texels. Another capture (`-DANISO_SEED=1234567u`), after that, had no differences.

`aniso_mixed_cube.cu` does the same for cubemaps: 640 lines of 512 reads in `aniso_mixed_cube.txt`, nine sizes, layers beyond both ends, and derivatives over the whole
cube. All were equal at the first try. In a second capture (`-DANISO_SEED=1234567u`) one read of 327,680 had a zero with the other sign, which showed
[one rule more](#weights-of-zero). A third one (`8080u`), after that, had no differences.

### The level of several samples

`aniso_level.cu` reads mipmaps whose
level l is 256 l everywhere, so that a read gives its level whatever its samples are. `aniso_level.cpp` replays 308 lines of 768 reads with
the arithmetic of `emu/texture.cpp`, all equal to two runs on the GB10: `tex1DGrad`, `tex2DGrad`, `tex2DLayeredGrad` and both cubemap
gradients, limits from 2 on, round, long and flat footprints, zeros, subnormals, NaN, infinities, bias and clamps.

- The length of a footprint is what gives the level of a read with one sample: the longest of both derivatives and of 11/16 of their sum
  and their difference. The area is the determinant of the derivatives, by the ten-digit multiplier and adder of the unit.
- The width is area / length, taken as a difference of two logarithms from the table of the levels, and never more than the length.
- The level is that of the width, or of length / `maxAnisotropy` where that is larger. The logarithm of the limit is cut to sixteenths of a
  level: 6, 10 and 12 count as 5.91, 9.94 and 11.81.
- Bias, the steeper step and the clamps come after that, as for one sample.
- A footprint that crosses an edge of a cubemap has the level of one sample.

`aniso_level.py` also runs the replay with eight faults. The next level and the level before must change every line.

### The samples along an axis

`aniso_samples.cu` reads textures that show the weight of every column and row. `aniso_samples.cpp` replays 264 lines of 512 reads, all equal
to two runs on the GB10. **The subset:** `tex1DGrad`, `tex2DGrad` and `tex2DLayeredGrad`, normalized coordinates, clamp and wrap, point and
linear texels, a point filter between levels, limits from 2 on, and derivatives that each have one part that is not zero, or none.

- The ratio is length / width in the logarithms of the level, with a width of at least one texel, up to the limit. A ratio of 1 is one sample.
- **Up to 2** there are two samples of one half, 1 - 1/ratio texels to each side. That is cut to 1/128, up for a derivative along the axis
  and down for one against it.
- **Over 2** the samples are one texel of the level apart, evenly around the middle. Each has the weight 1/ratio in eight digits, cut to
  1/1024. There are as many as it takes to reach 1, an even number, and the outer two share the rest.
- With a linear filter the weight goes to the two columns, then from each to the two rows, in steps of the eighth digit of the
  inner weight: 1/256 for one sample, 1/512 for a weight over 1/4, and else 1/1024. A tie between columns goes to the right one. A tie between rows goes to the upper one in the left column, and to the lower
  one in the right column.

The rule was then tried on two more captures with other reads (`-DANISO_SEED=777001u` and `31337u`): none of 270,336 reads differed. Seven
faults must be noticed, among them samples half a texel off and equal weights.

### The samples at any angle

With `-DANISO_DIAGONAL` the same program reads with footprints that are not along an axis: 176 lines of 512 reads in `aniso_diagonal.txt`, and
176 more in `aniso_leaning.txt` (`-DANISO_LEANING -DANISO_SEED=90210u` too), where the two derivatives lean to each other. All are equal.
**The subset:** `tex2DGrad` and `tex2DLayeredGrad`, lengths of 1 to 32 texels at any angle, a width of nothing, across, or leaning, and else
as above. Counts and weights are as along an axis. New are the direction of the row and its step:

- The direction is that of the longest of dx, dy, and 11/16 of their sum and of their difference, the longer less the shorter. The lengths
  are compared in ten digits. If two are alike, the first of dx, the sum, dy and the difference counts.
- The larger part of the direction is cut to four digits and the smaller one to the same step. Both are then taken in the middle of
  their step. A smaller part under a quarter of a step is zero.
- That vector, made one texel long and rounded to 1/64 on each axis, is the step from sample to sample. So the samples are one texel apart
  along the slant, not along an axis: on the diagonal, 45/64 on both.
- Two samples, up to a ratio of 2, are the step times 1 - 1/ratio away from the middle, to the nearest 1/128 on each axis, a half up.

The textures here also show the weight of the stripes across columns and rows. Without them a row of samples looks almost like its mirror
image. Six more captures with other seeds, four of them leaning, had 540,672 reads, and none differed. Among the faults that must be noticed are a mirrored direction, the wrong axis, and samples a texel apart along the longer axis.

### The blend

`aniso_blend.cu` makes the same reads, along an axis and at any angle, from textures whose texels have any value, unlike beside each other.
`aniso_blend.cpp` replays 1,200 lines in `aniso_blend.txt` and 800 in `aniso_blend_diagonal.txt`, 1,024,000 reads of four channels, all equal to
two runs on the GB10. **The subset:** that of the samples above, limits of 2, 4, 6, 10 and 16, and texels of four channels: signed and
unsigned normalized integers of 8 and 16 bits, sRGB, FP16 and FP32, the last two also with zeros, subnormals, infinities and NaN.

- All samples are one weighted sum that is rounded once. They are not rounded one by one and then averaged.
- Normalized integers are summed exactly, in 1/1024, and rounded to 16 bits as for one sample.
- Of floating-point and sRGB texels, the four of a sample are cut to the largest of these four, as for one sample, not to that of all samples.
- The samples are then added in digits of base 16, from the first to the last along the row: two at a time, and four at a time for
  sRGB. Of sRGB no digit under 2^-22 is kept: a texture of the darkest codes shows it.
- An infinity or a NaN counts as for one sample, also where its weight is rounded to zero.

Three more captures (`-DANISO_SEED=777001u`, `5551212u` and `8675309u`), with other reads and other texels, had 3,072,000 reads, and none
differed. Nine wrong blends must be noticed, and `aniso_level.py` checks that none of them moves a sample or changes a weight.

### Between two levels

With `-DANISO_LEVELS` the same program reads mipmaps with a linear filter between levels, where both levels have texels of their own: 600 lines
in `aniso_between.txt` and 400 in `aniso_between_diagonal.txt`, 512,000 reads, all equal to two runs on the GB10. **The subset** is that of
the blend, for `tex1DGrad`, `tex2DGrad` and `tex2DLayeredGrad` of mipmaps.

- The level, its bias and its steeper step are those above, and the next level has the share of the last eight bits. Each level has a row of its own.
- In the level before, the row has the ratio and the weights of one level. The steps are 2^share times as long, that in 1/64 rounded up from
  3/4 on. The product with each part of the direction is cut down to 1/64. Up to a ratio of 2, the distance of the two samples is stretched
  after it is rounded, to 1/128.
- In the next level a texel is twice as large: the ratio is 2^(1 - share) times smaller, and the steps are one texel of that level. So it often has
  fewer samples, down to one.
- The inner weights are multiplied by the share of the level. Their sums from the middle outward are rounded, a tie down in the first
  half of the row and up in the second, and the outer two get the rest.
- All samples of both levels are one sum, rounded once: first the level before, then the next one. The four at a time of sRGB begin anew with the next level.
- If two derivatives are exactly opposite, the direction is that of the second less the first.

Three more captures with the seeds above had 1,536,000 reads, and none differed. Fourteen wrong blends must be noticed: those above, the levels in the other order or in turns, each
level rounded by itself, the texels of the other level, and sRGB samples added across levels.

### Over the edges

With `-DANISO_EDGES` the reads of the last section go to the edges of planes: of 8 reads, 6 are within 16 texels of an edge, 2 of these near a
corner, and one is anywhere from -2 to 3. There are 480 lines in `aniso_edges.txt` and 480 in `aniso_edges_diagonal.txt`, 491,520 reads, all equal
to two runs on the GB10. **The subset:** `tex2DGrad` and `tex2DLayeredGrad` of mipmaps with a linear filter between levels, mirror on both
axes, border on both, and one of each, limits of 2, 6 and 16, and the ten kinds of texels. The border color is none of the texels, and is partly under 0 or over 1.

- Nothing here is new: a coordinate is folded and cut as for one sample, the row starts there, and each texel of each sample is then mirrored
  or taken from the border by itself, in its own level. The weights are those of a row inside.
- The border color has the bits that a read with one sample gives it, and is blended as a texel.

Three more captures with the seeds above had 1,474,560 reads, and none differed. Fifteen wrong blends must be noticed: the fourteen above, and mirror
in place of border and border in place of mirror, with the samples where they are.

### Cubemaps

`aniso_cube.cu` reads three cubemaps, one of them with an odd side and one
with layers, whose texels are their own on every face, level and layer. The emulator and, with faults, `aniso_cube.cpp` replay its 960 lines in
`aniso_cube.txt`, 491,520 reads, all equal to two runs on the GB10. **The subset:** both filters, between texels and between levels, with and without `seamlessCubemap`, limits of 2, 4, 6 and 16, the ten kinds of texels
above, and derivatives that stay on a face or leave it. The address mode is clamp.

- The driver reads at three places: at, at + dx and at + dy. If they are not on one face, there is one sample, at the level of a read with one sample.
- On one face, the differences of the three places, in texels of the first level, are the derivatives of a plane. Row, level and weights are those of a plane.
- The row may run over an edge all the same. Without a filter between texels, or without `seamlessCubemap`, its samples then stay at the edge of the face.
- With both, the next face lies flat beside the first one, and the row goes on over it, as many texels as it takes. What is beyond that face too is its last texel; only a lowest level
  makes a row that long.
- In a corner, where both coordinates are over an edge, there is no texel. A sample that would have one there is first moved back until it is beside the corner. At the end
  of a side it then has a weight of 255/256, not 1. The rest is as for one sample: the missing weight goes to the other three texels.
  An infinity or a NaN in one of the three counts, also with no weight at all.
- The blend is that of a plane.

Six more captures (`-DANISO_SEED=777001u`, `5551212u`, `8675309u`, `90210u`, `31337u` and `24680u`, the last two after all rules were found) had 2,949,120 reads, and
none differs.
Of the reads, 1 in 5 has derivatives that leave the face, 1 in 5 a row that runs over an edge, and 1 in 8 a corner. Seventeen faults must be noticed. The texels of the opposite face,
of the other level and all wrong blends leave the samples and weights as they are.

**Not in these replays**: lines (`tex1DGrad`) with mirror or border, derivatives that are NaN, infinite or
subnormal, `disableTrilinearOptimization`, and integers that are not normalized.

## Weights of zero

A weight in the middle of a blend may be rounded to zero. `zero_weight.cu` reads planes, cubemaps and volumes of 1, 2 and 4 texels a side whose texels are mostly
negative zeros: 480 lines of 1,024 reads in `zero_weight.txt`, the same in two runs on the GB10, with one sample and with several. Another capture
(`-DZERO_SEED=4711u`) had no differences.

- A NaN or an infinity with a weight that is rounded to zero shows all the same, also in the three texels at the corner of a cubemap.
- A result of zero is negative if all these texels are negative zeros. A number that is not zero makes it positive, whatever its sign. A subnormal
  number is a zero in FP32, not in FP16.

## Long sides

**Which are made.** `side_limits.cu` asks for 94 textures at a limit, one over it, and with two long sides together; `side_limits.txt` has what a GB10 answers. No
reads. A refusal is always `cudaErrorInvalidValue`, by the call that makes the array, or for pitched memory by the one that makes the object.

| Texture | Largest on a GB10 |
|---|---|
| 1D | 131,072; 32,768 if surfaces may use it |
| 2D | 131,072 x 65,536 |
| 2D in pitched memory | 131,072 x 65,000, and a pitch of 2,097,120 bytes |
| 3D | 16,384 x 16,384 x 16,384, or 8,192 x 8,192 x 32,768 unless surfaces may use it |
| 1D and 2D with layers | 32,768 on a side, 2,048 layers |
| 1D and 2D with levels, 2D for gather | 32,768 on a side |
| Cubemaps | 32,768 on a side, 2,046 faces |

A 1D buffer of more than 2^28 texels is bound all the same. `check.py` also holds the answers against one limit of 16,384 for every side, as the emulator once had:
it must be wrong both ways.

**What reads give.** `long_sides.cu` reads textures with one long side and 2 texels on the others, without a filter: 806 lines in `long_sides.txt`, of which 558 are
of 1,024 reads. `long_sides.cpp` gives them all without any code of the emulator, and notices wrong coordinates. `long_filter.cu` has 1,472 lines more: linear
filters, `tex2Dgather`, later levels, derivatives, arrays for surfaces, cubemaps of up to 20,011 texels a side, and sides of all lengths together. The emulator gives
every line of both, and those of two more captures of the second (`-DLONG_SEED=777001u` and `4242u`).

- A coordinate from 0 to 1 keeps 21 digits after the point. On a level whose width or height is over 8,192 texels it keeps 22, and over 16,384 it keeps 23, on both
  of these axes. Lines and planes without layers, levels and gather have the 23 only over 65,536.
- The depth of a volume keeps 22 digits over 2,300 texels and 23 over 16,384, whatever the width and height. These two have no fewer digits than the depth.
- Coordinates in texels, filters and address modes are as for short sides.

Derivatives on cubemaps follow the same rule up to the largest side: [texture_cube_gradient](../texture_cube_gradient/README.md).

Not compared: other reads of cubemaps with a side from 20,012 on, and volumes over 2.4 GB. There a
GB10 gave zeros for all levels after the first, and other texels far down in the first one; the emulator reads them like smaller ones.

## Filtered reads at the longest sides

`limit_filter.cu` makes lines, planes, pitched memory, layers, mipmaps and volumes with one long side: three texels and one texel below the longest that a GB10 takes, that
side, and one more. `limit_filter.txt` has 72 answers of the calls, apart from 168 lines of 1,024 reads with a linear filter; two runs on the GB10 were the same.
One texel over, each of the ten shapes is refused with `cudaErrorInvalidValue`: by the array, or for pitched memory by the object.

`limit_filter.cpp` works out every line without any code of the emulator, and also those of a second capture (`-DLIMIT_SEED=777001u`). No two texels are alike, and
their blends are exact, so a result shows both texels and the weight. The reads go to both ends, to the powers of two, and to the edges between two weights.

- A coordinate from 0 to 1 keeps 22 digits after the point on these sides, and 23 over 16,384 texels; plain lines, planes and pitched memory have the 23 only over 65,536.
- Then the place is rounded to 1/256 of a texel, a tie up.

`limit_filter.py` runs seven faults. The old rule, 22 digits on all sides over 8,192, must change all 84 lines that have 23, and no other; a limit that is one too high
the ten refusals, and no read. The short sides are read in the middle of a texel, and only the first level of a mipmap: no other blends are in here.

## Copies

`copies.cu` copies between arrays of 7 layouts, with texels of 1, 2, 4, 8 and 16 bytes, and pitched memory of the host and of the device, in
both directions. Its 3,116 lines in `copies.txt` have the error and a digest of the whole target, and were the same in two runs on the GB10:

- With an array on one side, `srcPos.x` or `dstPos.x` of the memory counts texels, not bytes. The comment in `cuda_runtime_api.h` says bytes
  (`unsigned char`). For texels of 1 byte the two are the same.
- `cudaErrorInvalidPitchValue`: several rows with a pitch, in bytes, below `extent.width`, in texels; or several slices with `ysize` below
  `extent.height`. `cudaErrorInvalidValue`: a pitch or `ysize` that is not 0 and does not hold the position and the extent together.
- One row needs no pitch, and one slice no `ysize`: a 0 is then the position and the extent together.
- The layers of a 1D array lie one pitch apart in memory of the device, whatever `ysize` says; the first is where `ysize` has it.
  In memory of the host they are `ysize` rows apart.

A GB10 tells the two kinds of memory in the last rule apart by the pointer, and so does the emulator (the runtime asks the pointer since #346),
so all 3,116 lines are compared. `texture_copies_by_kind` goes by `kind` instead, and must differ in exactly six lines: those with
`cudaMemcpyDefault` for memory of the device, or with a `kind` that names the wrong side, and an `ysize` that is not 1.

## Resource views

`views.cu` makes 4,109 views on the GB10, and the emulator must give the same error or the same words (`views.txt`): all 15 kinds of
resource, right and wrong sizes, all ranges of levels and layers and some beyond the array, all pairs of the 24 uncompressed formats in
both read modes with both filters. Two runs on the GB10 gave the same. It showed what CUDA's documentation does not say:

- `cudaResViewFormatNone` is refused. A view must name a format, also the array's own.
- The first layer of a layered cubemap is counted in faces, and the number of layers in cubes: the second cube is 6 to 6.
- A level beyond the array is the last one.
- A layer beyond the array is taken too, and reads other memory. The emulator stops instead, and `views.txt` only has `outside` for these 110.
- A view of linear or pitched memory is not looked at.
- A 32-bit integer format gives whole numbers in every read mode, and is filtered as such. An 8 or 16-bit one gives fractions, unless the
  array has integers of 8 or 16 bits and the read mode is the element type.

Derivatives count in texels of the first level of the array, not of the view, for one sample and for several; the levels before the view are then
taken off. It shows where a side is not halved exactly. The part `TEXTURE_VIEW_GRADIENTS` of `emulator.cpp` has 120 lines of 256 reads: planes,
volumes and cubemaps with odd sides, views from each of four levels, `maxAnisotropy` 0, 2 and 16. The digests of a GB10 are in `check.py`;
two runs gave the same.

`views_mixed.cu` reads through views what the parts above have without one: 300 textures with a side of 16,385 to 131,071 texels and 700 with
derivatives, one or several samples, and with random formats, levels and layers (`views_mixed.txt`, 1,000 digests of 512 reads). Two runs gave the same.

## Reads without a filter, and seamless textures

`point_aniso.cu` has 956 lines (`point_aniso.txt`): eight kinds of resource, eleven formats and `maxAnisotropy` 0, 1, 2 and 16, for reads
without a level, with a level, with derivatives, and `tex2Dgather`. Two runs gave the same.

- With `maxAnisotropy` over 1 a texel goes through the arithmetic of a filter also where no filter is on, and whatever the read is: a subnormal is 0, a
  NaN has the bits of a blend, and signed bytes are widened as in a blend. Not in a volume, and not for whole numbers.
- `seamlessCubemap` is refused with `cudaErrorInvalidValue` for all but cubemaps, also for linear and pitched memory, with a view or without.

[texture_filter_installed](../texture_filter_installed/check.py) compares both with an emulator that is installed and moved.

## Again

```sh
nvcc -O2 -std=c++17 -arch=sm_121a tests/texture/capture.cu -o capture && ./capture     # on a GB10
nvcc -O2 -std=c++17 -arch=sm_121a tests/texture/aniso.cu -o aniso && ./aniso         # the same
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture/aniso_level.cu -o aniso_level && ./aniso_level
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture/aniso_samples.cu -o aniso_samples && ./aniso_samples   # -DANISO_DIAGONAL and so on
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture/aniso_blend.cu -o aniso_blend && ./aniso_blend         # -DANISO_DIAGONAL, -DANISO_LEVELS, -DANISO_EDGES
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture/aniso_cube.cu -o aniso_cube && ./aniso_cube
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture/aniso_mixed_cube.cu -o aniso_mixed_cube && ./aniso_mixed_cube
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture/zero_weight.cu -o zero_weight && ./zero_weight
nvcc -O2 -std=c++17 -arch=sm_121a tests/texture/copies.cu -o copies && ./copies      # the same
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture/aniso_mixed.cu -o aniso_mixed && ./aniso_mixed
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture/long_sides.cu -o long_sides && ./long_sides                # and long_filter.cu and side_limits.cu
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture/limit_filter.cu -o limit_filter && ./limit_filter
nvcc -O2 -std=c++17 -arch=sm_121a tests/texture/views.cu -o views && ./views         # the same, as with views_mixed.cu and point_aniso.cu
nvcc -x cu -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off -DTEXTURE_VIEW_GRADIENTS tests/texture/emulator.cpp -o view_gradients
python3 -B tests/texture/falsify.py                                                    # 136 faults in the rules, each must be noticed
```

`refuse.cpp` shows that what is missing stops with its name, and what the calls answer. See [the limits](../../docs/CUDA_SCOPE.md#opt-in-texture-objects).
