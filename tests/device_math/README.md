# FP32 functions with a whole number

The functions of `device_math.h` that take an order, a power or a vector, or give a whole number, `fabsf` and `abs(float)`, against the answers of a GB10 (driver 580.196.07) by CUDA's own
functions. `golden.txt` has digests for CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), each with subnormals kept (`keep`) and with `-ftz=true` (`ftz`):

| Set | Functions | Sample, in CTest | All inputs, `--all` |
|---|---|---|---|
| `norm` | `normf`, `rnormf` | the first 2^20 of them | 2^24 vectors of up to 70 components: 46 with zeros, NaNs, infinities, near the overflow and subnormal, then random ones |
| `order` | `jnf`, `ynf` | the first 2^20 | 2^23 pairs: 32 orders with 66 words, both sides of each change of method for orders 2 to 301, then random ones |
| `power` | `powif` | the first 2^20 | 2^24 pairs: 66 exponents with 66 words, both sides of the overflow and underflow for exponents up to 300, then random ones |
| `ilogb`, `fabs`, `abs` | `ilogbf`, `fabsf`, `abs(float)` | 5,038 words around each power of two, with the special ones | all 2^32 words |
| `lround`, `lrint` | `lroundf`, `llroundf`, `lrintf`, `llrintf` | 29,208 words: ties and their neighbors, powers of two, the ends of the range | all 2^32 words |

CTest also has 62 values that CUDA's description or arithmetic gives, and requires that the C library's functions, a length without scaling, and for `ilogbf` the bare exponent field miss every digest.
The C library's `ilogbf` is no control: on x86 it gives what a GB10 does.

`abs(float)`, `::abs(float)` and `std::abs(float)` are one instruction for both toolkits, that of `fabsf`, and have its digests: a NaN of any sign and payload gives 7FFFFFFF. The test also holds the other
overloads of `abs` to their types, and members called `abs` of classes from before and behind the header to their values.

The two toolkits differ in the set `order` alone. For orders of 2 and more `jnf` is NaN at 0 and near it in 13.0, and 0 or the small value in 13.5. The names of the header are 13.5's, and
13.0's with `CUDA_EMU_MATH_TOOLKIT=13000`, which the 13.0 tests set; `emu::device_math::Device<false>::jn<13000>(n, x)` and `jn<13050>` are each toolkit's.

```sh
ctest --test-dir build -R '^device_math_' --output-on-failure --no-tests=error
python3 -IB tests/device_math/check.py build/device_math_13.0_keep 13.0 keep --all
```

With a CUDA toolkit and a GB10, the same program asks the GPU. Nothing of the emulator is in it. For the lines of `ftz` add `-ftz=true`:

```sh
nvcc -std=c++17 -O3 -arch=sm_121a -DWITH_DEVICE tests/device_math/device.cu tests/device_math/check.cpp -o gpu
python3 -IB tests/device_math/check.py ./gpu 13.0 keep --freeze 6
```

Not compared: orders above 2,000 (some are in [jn_large_order](../jn_large_order/README.md)), vectors of more components, a dimension, order or exponent that the compiler knows, `-use_fast_math`.
