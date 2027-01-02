# The channel of tex2Dgather

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. 144 of them read with `tex2Dgather`, which gives one channel of the four
texels around a place: 32 cases with one channel, 47 with two and 65 with four, all twelve kinds of texels, all address modes, normalized coordinates or not. 16 of them have texels that
are NaN, infinite, subnormal or nearly overflow. 40 use the form that also tells whether a texel is resident. There is no new capture.

Each read asks for one of the channels 0 to 3: 55,519 for one that the texels have, and 18,209 for one that they do not have, which is 0. 53,771 of the first ones differ on the next
channel.

An installed and moved emulator read with `tex2Dgather` before, but only the second channel of four, in `texture_filter_installed`. `texture_modes_installed` has 52 of these digests, through
`emu::read_texture` and not CUDA's own function, and neither looks at the other channels.

[check.py](check.py) wants that

- no read changes if all other channels do, in the texels and in the border color;
- the next channel in place of the one asked for changes all 144 cases;
- the four texels taken from another corner first ({0, 0}, {1, 0}, {1, 1}, {0, 1}, the words of each read backwards, in place of the GB10's {0, 1}, {1, 1}, {1, 0}, {0, 0}) changes 36,980
  reads, in all 123 cases whose two rows differ. The other 21 are one texel high without a border in y, so both rows are the same texel and no order can show. The same fault put into
  `emu/texture.cpp` (as `gather begins at another corner` in [../texture/falsify.py](../texture/falsify.py)) makes these 123 cases differ from the GB10.

The words of each case lie between two guards of 1,024 words, which must stay as they were. [installed.py](installed.py) does the same with the moved package.

Mipmapped arrays are in [texture_mip_gather](../texture_mip_gather/README.md).
