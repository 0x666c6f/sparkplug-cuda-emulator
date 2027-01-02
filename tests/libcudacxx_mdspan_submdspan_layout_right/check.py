"""check.py --inputs IN writes the name of the cases, which submdspan.cu fixes. check.py OUT holds the words of submdspan.cu
to nvcc135.txt, the words of the same source built by nvcc 13.5 (CCCL 3.5.0) for the host, and their values to the mapping
arithmetic of ISO C++26 computed here. check.py OUT --reference writes nvcc135.txt from the words of that nvcc build."""
import hashlib, pathlib, struct, sys
HEAD = b'submdspan layout_right 3x4 static and dynamic, 5 slices\n'
ROWS, COLS, STRIDES = 3, 4, (4, 1)   # layout_right of 3 x 4
FULL = 'full'
SLICES = [((0, 3), (1, 3)), ((1, 3), (0, 2)), (FULL, 2), (FULL, FULL), (2, 1)]
NONE = 0xFFFFFFFF
def case(slices):
    """The words of one result, but for its layout type: from the source's strides, as ISO C++26 [mdspan.sub.map] computes them."""
    ext, st, off = [], [], 0
    for (s, n, stride) in zip(slices, (ROWS, COLS), STRIDES):
        if s == FULL: ext.append(n); st.append(stride)
        elif isinstance(s, tuple): ext.append(s[1] - s[0]); st.append(stride); off += s[0] * stride
        else: off += s * stride
    rank = len(ext); size = 1
    for e in ext: size *= e
    span = 1 + sum((e - 1) * s for e, s in zip(ext, st)) if size else 0
    elems = [off] if rank == 0 else [off + i * st[0] for i in range(ext[0])] if rank == 1 else [off + i * st[0] + j * st[1] for i in range(ext[0]) for j in range(ext[1])]
    return [rank] + (ext + [NONE] * 2)[:2] + (st + [NONE] * 2)[:2] + [off, span, 1, int(span == size), 1] + elems
def expected():
    """Per result: None where the layout code is, then the words; twice, for static and for dynamic extents."""
    return [[None] + case(s) for s in SLICES] * 2
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(HEAD); sys.exit()
    data = open(sys.argv[1], 'rb').read(); want = [w for r in expected() for w in r]; ref = pathlib.Path(__file__).with_name('nvcc135.txt')
    if len(data) != 4 * len(want): print(f'{len(data)} bytes, not the {4 * len(want)} of these results - not nvcc 13.5'); sys.exit(1)
    got = list(struct.unpack(f'<{len(want)}I', data)); digest = hashlib.sha256(data).hexdigest()
    if '--reference' in sys.argv: ref.write_text('# nvcc 13.5 (V13.5.79, CCCL 3.5.0), host build of submdspan.cu: SHA-256 of the words, then the layout codes of the 10 results (1 layout_right, 2 layout_left, 3 layout_stride)\n'
                                                 + digest + '\n' + ' '.join(str(got[i]) for i, w in enumerate(want) if w is None) + '\n')
    gold = ref.read_text().splitlines()[1:]; codes = [got[i] for i, w in enumerate(want) if w is None]
    wrong = [i for i, (w, g) in enumerate(zip(want, got)) if w is not None and w != g]
    same = digest == gold[0].split()[0] and codes == list(map(int, gold[1].split()))
    print(f'{len(SLICES) * 2} results, {len(want)} words: {len(wrong)} not the ISO C++26 mapping{", first at word " + str(wrong[0]) if wrong else ""}; layouts',
          ' '.join(map(str, codes)), '-', 'nvcc 13.5' if same else 'NOT nvcc 13.5')
    sys.exit(bool(wrong) or not same)
