"""check.py --inputs IN writes the cases. check.py OUT holds the answers of managed.cu to gb10.txt, and the layout to the numbers of Python.
check.py OUT --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, struct, sys
M = 0xFFFFFFFF
# rows, columns and the two strides: rows first, columns first, rows and columns with gaps, and extents of one
CASES = [(4, 5, 5, 1), (5, 5, 1, 5), (3, 7, 9, 1), (5, 3, 1, 6), (2, 8, 16, 2), (1, 9, 40, 3), (7, 1, 2, 14), (6, 6, 1, 7)]
KINDS = 'managed device malloc pinned'.split()
def mix(v): v ^= v >> 16; v = v * 0x85EBCA6B & M; v ^= v >> 13; v = v * 0xC2B2AE35 & M; return v ^ v >> 16
def layout():
    """The words of the cases, as the layout and the kernel give them."""
    out = []
    for c, (r, n, s0, s1) in enumerate(CASES):
        span = (r - 1) * s0 + (n - 1) * s1 + 1; size = r * n; where = [i * s0 + j * s1 for i in range(r) for j in range(n)]
        assert len(set(where)) == size  # each case is a layout_stride that is unique, as the standard requires
        buf = [mix(k + (c << 16)) for k in range(span)]; read = [buf[w] for w in where]
        for k, w in enumerate(where): buf[w] = (buf[w] * 3 + k) & M
        out += [r, n, s0, s1, span, size, 1, int(span == size), 1] + read + where + [buf[w] for w in where] + buf
    return out
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(struct.pack('<I', len(CASES)) + b''.join(struct.pack('<4i', *c) for c in CASES)); sys.exit()
    want = layout(); data = open(sys.argv[1], 'rb').read()
    if len(data) != 4 * (len(want) + 12): print(f'{len(data)} bytes, not the {4 * (len(want) + 12)} of the layout of these cases - not the GB10'); sys.exit(1)
    words = struct.unpack(f'<{len(want) + 12}I', data); got, space = list(words[:len(want)]), words[len(want):]
    digest = hashlib.sha256(data[:4 * len(want)]).hexdigest(); g = pathlib.Path(__file__).with_name('gb10.txt')
    if '--digests' in sys.argv:
        g.write_text('# GB10, CUDA 13.5: SHA-256 of the words of the cases, then is_managed, is_host_accessible and is_device_accessible of ' + ', '.join(KINDS) + ' memory\n'
                     + f'{digest} layout\n' + ' '.join(map(str, space)) + ' space\n')
    gold = g.read_text().splitlines()[1:]; bad = 0
    wrong = [i for i, (a, b) in enumerate(zip(want, got)) if a != b]
    if wrong or digest != gold[0].split()[0]: bad += 1; print(len(wrong), 'of', len(want), 'words are not those of the layout; first at', wrong[:1], 'NOT the GB10' if digest != gold[0].split()[0] else '')
    ref = list(map(int, gold[1].split()[:12]))
    for k, name in enumerate(KINDS):
        if list(space[3 * k:3 * k + 3]) != ref[3 * k:3 * k + 3]: bad += 1; print(name, 'memory: managed, host, device', space[3 * k:3 * k + 3], 'the GB10', ref[3 * k:3 * k + 3])
    print(f'{len(CASES)} cases, {len(want)} words: {len(wrong)} not the layout; address space of {len(KINDS)} kinds of memory:', ' '.join(f'{n}={"".join(map(str, space[3 * k:3 * k + 3]))}' for k, n in enumerate(KINDS)), '-', 'not the GB10' if bad else 'the GB10')
    sys.exit(bool(bad))
