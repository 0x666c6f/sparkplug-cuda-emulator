# hypot of doubles where plain squares fail

`hypot` scales both numbers by a power of two that fits the larger one, so that no square overflows or gets subnormal. A plain root of x * x + y * y fails from about 2^511.5 on, where the sum gets infinite,
and below 2^-511, where the squares lose places and then get 0, though the length itself is a common number.

`pairs.txt` has 330 pairs with a GB10's `hypot`: the words of x and y, the answer, and the kind of pair, 30 of each. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the same, each with and without `-ftz=true`,
which has no part in FP64.

| x, y | Answer | |
|---|---|---|
| DF3CCEDDC08359CA, 5FF2059B6CFD7DBF | 5FF2059B8403DD6E | above 2^512: the square is infinite |
| 5FF00000000002CE, 5FC3005338C13090 | 5FF02CE295F03CE9 | just above 2^512 |
| DFE6EA4786B7B20D, 5FE7D31E3EC31EE2 | 5FF087352F31485B | below 2^512: each square is finite, and the sum is not |
| 9FC3AB41FC056D7A, 1FF9F29ED21CFCBB | 1FFA105F719480A6 | below 2^-511: the squares are subnormal |
| 1FFFFFFFFFFFFAD1, 1FF98FFE55DA51D3 | 20047A70ADA7A9F2 | just below 2^-511 |
| 9F84E6DA96BF322C, 9F382DA0252F72A0 | 1F84EA5948111D18 | below 2^-515: few places of the squares are left |
| 9F935F6030688415, 200993EB77837D23 | 20099408CFE1C3E5 | the square of the smaller number alone is subnormal |
| 1E4AB5D57BF169C1, 9E6372F77F62A93C | 1E649040BDE292CA | about 2^-537: the squares are 0 or nearly so |
| FFD7A861FA250C70, FFD64599418AF1FF | 7FE03EF757EE4ACE | both below 2^1023, the length above it |

`tests/hypot_double` has numbers far beyond these bounds and few beside them: a scale that starts late below 2^512 or below 2^-511 passes it. The words are the exact length rounded once, or at most two places
from it, since `hypot` rounds more than once.

```sh
python3 -IB tests/hypot_double_scale/check.py            # this tree
python3 -IB tests/hypot_double_scale/check.py PREFIX     # the include directory of an installed package
bash tests/hypot_double_scale/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both FP32 modes, and asks `hypot` and `std::hypot`. The controls are the expected words with the last bit turned, and copies of the header
that take plain squares everywhere, from 2^512 to 2^513, from 2^511 to 2^512, from 2^-512 to 2^-511, from 2^-513 to 2^-512 or from 2^-511 to 2^-510, or give infinity from 2^1023 on. `check.py` works out in
whole fractions which answers each of them changes, and it has to be refused for exactly these.
