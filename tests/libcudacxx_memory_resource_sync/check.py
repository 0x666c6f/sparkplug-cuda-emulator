# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes an empty input. check.py FILE holds the lines resource.cu wrote to expected.txt,
which are what CCCL 3.5.0 documents: an alignment is accepted when it divides 256 (default_cuda_malloc_alignment),
other alignments throw std::invalid_argument, allocations are 256-aligned, two legacy resources compare equal when
their flags are equal, and references compare as the resources they refer to. CPU only: no GB10 capture."""
import pathlib, sys

if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(b''); sys.exit()
    got = pathlib.Path(sys.argv[1]).read_text().splitlines()
    want = pathlib.Path(__file__).with_name('expected.txt').read_text().splitlines()
    bad = [w for w, g in zip(want, got) if w != g] + (['the number of lines'] if len(got) != len(want) else [])
    print(f'{len(want)} lines: {len(bad)} not as CCCL 3.5.0 says' + (f'; the first: {bad[0]!r}' if bad else ''))
    sys.exit(bool(bad))
