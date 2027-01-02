# Stores and loads of every width on peers of a 12-block cluster

In 2 clusters of 12 blocks, rank r stores into its own 16 bytes in the inbox of rank (r + 5) mod 12 through `__cluster_map_shared_rank`:
- a `uint8_t` at byte 1, a `uint16_t` at bytes 2-3, a `uint32_t` at bytes 4-7 and a `uint64_t` at bytes 8-15; byte 0 stays;
- a `uint4` into a second inbox.

It also loads a `uint4` and a `double2` from rank (r + 7) mod 12. Each block records its 96 words and what it loaded: 2,496 words.

**Control (`--wrong-peer`):** it maps to (r + 6) and (r + 8), and 576 words then differ.

GB10: sm_121a emits `st.shared::cluster.b8/.b16/.b32/.b64/.v4.b32` and `ld.shared::cluster.v4.b32/.v2.b64`. Gate 2318 gave `gb10-2318.txt`. `check.cpp` builds unchanged for both sides.
