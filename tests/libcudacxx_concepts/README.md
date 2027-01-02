# `<cuda/std/concepts>` in a kernel

`concepts.cu` asks 27 concepts of 12 types in device code: `int8_t`, `uint16_t`, `int`, `unsigned long long`, `float`, `double`, `bool`, a class `Base` with `==` and `!=`, `Derived` from it, a move-only class, a class without a default constructor that is made from an `int`, and `int*`.

- **Concepts:** `same_as`, `integral`, `signed_integral`, `unsigned_integral`, `floating_point`, `derived_from`, `convertible_to`, `common_with`, `common_reference_with`, `assignable_from`, `constructible_from`, `default_initializable`, `move_constructible`, `copy_constructible`, `destructible`, `swappable`, `movable`, `copyable`, `semiregular`, `regular`, `equality_comparable`, `totally_ordered`, `invocable`, `predicate`, `relation`, `equivalence_relation`, `strict_weak_order`.
- **In use:** a function takes one of seven paths by the concepts of its type, and `ranges::swap` swaps two values of each type, 2,048 rows in all. The path of `float` and `double` computes with whole numbers: an operator of floats would give the host's NaN in the emulator (EMU-LCX-HOST-FLOAT-OPERATOR-NAN-01).
- **GB10:** gate 2403, twice the same, every bit. **Python:** the table of which type meets which concept follows C++17 (`bool` is an unsigned integral; an aggregate is not made from parentheses before C++20; `int` converts to the class made from it).
- **Control:** `-DFAULT_NO_SWAP` leaves the values unswapped, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a concepts.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_concepts_replay` holds the answers to gb10.txt, `libcudacxx_concepts_faults` builds the program with each of -DFAULT_NO_SWAP and requires that each misses them,
and `libcudacxx_concepts_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
