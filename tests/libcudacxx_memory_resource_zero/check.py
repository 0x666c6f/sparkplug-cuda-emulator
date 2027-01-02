# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes an empty input. check.py FILE holds the lines zero.cu wrote to gb10.txt, the answers of a GB10
(gpuq gate jobs 3447 and 3459, CUDA 13.5, two rounds each, the same lines), whose SHA-256 is fixed here."""
import hashlib, pathlib, sys
GB10 = 'af77176641cbbc96be5a11f431aca072d37faaf66c8430387c1664255523e5aa'

if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(b''); sys.exit()
    g = pathlib.Path(__file__).with_name('gb10.txt')
    assert hashlib.sha256(g.read_bytes()).hexdigest() == GB10, 'gb10.txt is not the GB10 capture'
    want, got = g.read_text().splitlines(), pathlib.Path(sys.argv[1]).read_text().splitlines()
    bad = [w for w, x in zip(want, got) if w != x] + (['the number of lines'] if len(got) != len(want) else [])
    print(f'{len(want)} lines: {"the GB10" if not bad else f"{len(bad)} not as the GB10; the first: {bad[0]!r}"}')
    sys.exit(bool(bad))
