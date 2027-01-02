# nan of a tag

`nan(tag)` of a double reads its tag as `nanf` does (see [nanf_tags](../nanf_tags/README.md)): a number in C's way, hexadecimal after `0x` or `0X`, octal after a `0`, else decimal, which has to fill the whole tag; one too large for 64 bits counts as the largest. Its low 51 bits are the payload of the quiet NaN 7FF8000000000000, and any other tag gives that NaN itself.

| Tag | `nan` | |
|---|---|---|
| `"123"` | 7FF800000000007B | |
| `"4294967296"` | 7FF8000100000000 | 2^32, which nanf loses |
| `"2251799813685247"` | 7FFFFFFFFFFFFFFF | 2^51 - 1, the largest payload |
| `"2251799813685248"` | 7FF8000000000000 | 2^51: no bit left |
| `"18446744073709551616"` | 7FFFFFFFFFFFFFFF | above 2^64 - 1 |
| `"12abc"` | 7FF8000000000000 | not a number of the whole tag |

`tags.txt` has the 53 tags of nanf_tags with a GB10's word of `nan`, captured with the same program for `sm_121a` with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`, which does not touch doubles: all four are the same.

```sh
python3 -IB tests/nan_tags/check.py            # this tree
python3 -IB tests/nan_tags/check.py PREFIX     # the include directory of an installed package
bash tests/nan_tags/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `nan` and `std::nan`: 106 answers. The controls are the words with the last bit turned, and copies of the header that read a leading 0 as decimal, leave out the characters behind a number, take a number too large modulo 2^64, or keep 50 bits. Each is refused for exactly the answers that it changes.

`nan` is a macro of one argument, so a `nan` without parentheses, as `rounding::Number::nan`, stays. half.h has a `nan(a)` of its own, which is renamed in each of its uses when it stands on the same side of `device_math.h`, as that header asks.
