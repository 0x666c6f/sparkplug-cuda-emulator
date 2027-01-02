# Masks that name lanes which have ended, from an installed package

PTX leaves such lanes out of a vote, a match, a shuffle or a reduction. [partial_votes](../partial_votes/README.md), [partial_shuffles](../partial_shuffles/README.md) and [ended_reductions](../ended_reductions/README.md) hold the emulator of the build tree to that. Here the same three kernels, unchanged and behind `nvcc.h`, run from a package that was installed and moved.

| What | How much |
|---|---:|
| Operations: 4 votes, 8 matches, 16 shuffles with two sets of cases, 9 reductions | 53 digests of a GB10, those of the three tests |
| Words | 3,160,064 |
| of these, answers over a mask that names a lane which has ended | 414,370 |
| of these, words of lanes that do not call or have ended, which must stay as they were | 787,836 |

- **Each program** runs in five orders of the lanes, with and without the race check, and looks at 256 guard words on both sides of its output.
- **Controls:** a wrong mask, a wrong lane, and ended lanes that take part. `controls.txt` has the digest of each, worked out by the rules in Python. A GB10 gave those of the nine reductions.
- **Faults:** `check.py --faults` plants four in the scheduler: an ended lane still counts, one is waited for, a match names one, and the value that one gave to an earlier match still has to agree. The first two show in all ten parts, the others in the matches.

```sh
ctest --test-dir build -R '^ended_lanes_' --output-on-failure --no-tests=error
```
