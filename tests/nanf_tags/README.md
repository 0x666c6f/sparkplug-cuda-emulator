# nanf of a tag

`nanf(tag)` is a quiet NaN whose payload comes from the tag. On a GB10 the tag is read as a number in C's way: hexadecimal after `0x` or `0X`, octal after a `0`, else decimal. It has to fill the whole tag, so a sign, a space or any other character gives the plain NaN 7FC00000, and so does the empty tag. A number too large for 64 bits counts as the largest one. Its low 22 bits are the payload.

| Tag | `nanf` | |
|---|---|---|
| `""` | 7FC00000 | |
| `"123"` | 7FC0007B | decimal |
| `"017"` | 7FC0000F | octal |
| `"0x1f"` | 7FC0001F | hexadecimal |
| `"4194303"` | 7FFFFFFF | 2^22 - 1, the largest payload |
| `"4194304"` | 7FC00000 | 2^22: no bit left |
| `"08"`, `"12abc"`, `" 1"`, `"-1"` | 7FC00000 | not a number of the whole tag |
| `"18446744073709551616"` | 7FFFFFFF | above 2^64 - 1 |

`tags.txt` has 53 tags, each as its bytes in hexadecimal (`-` for the empty one), with a GB10's word. They were captured with `capture.cu` for `sm_121a` with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with subnormals kept and with `-ftz=true`: all four are the same. The C library of the host gives the same words, but it is not CUDA's function: with `device_math.h` the name is the emulator's own.

```sh
python3 -IB tests/nanf_tags/check.py            # this tree
python3 -IB tests/nanf_tags/check.py PREFIX     # the include directory of an installed package
bash tests/nanf_tags/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `nanf` and `std::nanf` with each tag read at run time: 106 answers. The controls are the expected words with the last bit turned, and copies of the header that read a leading 0 as decimal, leave out the characters behind a number, take a number too large modulo 2^64, or keep a payload of 21 bits. Each is refused for exactly the answers that it changes, as a model of the rule in `check.py` tells.

`nan` of a double reads the tag in the same way, with 51 bits: see [nan_tags](../nan_tags/README.md).
