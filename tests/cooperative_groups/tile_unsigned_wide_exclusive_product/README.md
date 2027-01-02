# Unsigned 64-bit tiled exclusive product

Two adjacent four-lane tiles perform an exclusive scan with a custom
multiplication operator. Each tile starts with the observed rank-zero value
of zero, and the first tile exercises unsigned wraparound. The two
768-byte captures came from a CUDA 13.5.79 sm_121a run on GB10 (gate 3894).

The replay checks both captures, every guard and inactive record, and
rejects the eight-lane control as the nominal result. Substituting any of
the four changed prefixes (lanes 4–7), or using one at either tile leader,
also fails the nominal comparison.
