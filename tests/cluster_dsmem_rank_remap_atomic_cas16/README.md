# 16-bit atomicCAS on a cluster peer's shared memory

In each 4-block cluster, ranks 0 and 1 call `atomicCAS(unsigned short*)` through `__cluster_map_shared_rank` on the low and the high half of word 1 of ranks 2 and 3.
- **Rank 0** compares with the exact half, so it swaps.
- **Rank 1** compares with bit 15 flipped, so it keeps the half.
- **Isolation:** a 16-bit CAS must change only its own half. Words 0 and 2 stay.

**What it checks:**
- 8 returned halves;
- 4 final words;
- 20 unchanged words.

**Wrong-peer control:** it swaps the two target ranks. 8 old values and 4 final words then differ.

**Emulator mutant:** a CAS done on the whole 32-bit word is caught.

GB10: sm_121a emits `atom.shared::cluster.cas.b16`. Gate 2318 gave `gb10-2318.txt`. `check.cpp` builds unchanged for both sides.
