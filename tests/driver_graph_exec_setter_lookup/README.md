# Driver executable graph setter lookup

CUDA 13.5 names the typed executable memcpy, memset and host callback
setter lookup ABIs at CUDA 10.2. GB10 rejects each at 10010 and 10019 and
returns the same callable pointer at 10020 and 13000. The fixture
exercises all three pointers on the same executable and verifies both
updated behavior and rejection of the wrong node type.

Gate 3502 ran the unchanged probe twice, yielding 22 matching rows with
SHA-256 `541487856e4701feb5be8bffeea91ead231ffa74560dd2b55085e8ae15d9518f`.
The baseline differs on six lookup rows. The relocated consumer rejects
a control making the host setter available too early and a control that
drops the host callback update while reporting success. This tranche
changes only lookup boundaries for the three typed API names.
