"""Compare little-endian triples against the frozen finite CPU fixture."""
import hashlib
import json
from pathlib import Path
import struct
import sys

capture, oracle, destination = map(Path, sys.argv[1:])
data, frozen = capture.read_bytes(), oracle.read_bytes()
rows = frozen.decode('ascii').splitlines()
if len(rows) != 1472 or len(data) != 24 * len(rows):
    raise ValueError(f'wrong input lengths: {len(rows)} rows and {len(data)} bytes')
streams = ('fused', 'wrong-mode', 'split')
modes = ('rn', 'rz', 'ru', 'rd')
unexpected = {name: [0]*4 for name in streams}
relative = {name: [0]*4 for name in streams}
table = ['row\tcase\tmode\tstream\ta\tb\tc\tfused_reference\tstream_reference\tgb10']
for i, (line, outputs) in enumerate(zip(rows, struct.iter_unpack('<3Q', data), strict=True)):
    label, mode, a, b, c, *answers = line.split()
    m = int(mode)
    for name, reference, got in zip(streams, answers, outputs, strict=True):
        word = f'{got:016x}'
        unexpected[name][m] += word != reference
        relative[name][m] += word != answers[0]
        if word != answers[0] or word != reference:
            table.append('\t'.join((str(i), label, modes[m], name, a, b, c,
                                    answers[0], reference, word)))
destination.joinpath('differences.tsv').write_text('\n'.join(table) + '\n')
result = {'words_per_stream': len(rows), 'mode_order': modes,
          'unexpected_by_mode': unexpected, 'changes_from_fused_reference': relative,
          'capture_sha256': hashlib.sha256(data).hexdigest(),
          'oracle_sha256': hashlib.sha256(frozen).hexdigest()}
report = json.dumps(result, indent=2) + '\n'
destination.joinpath('comparison.json').write_text(report)
print(report, end='')
if any(any(counts) for counts in unexpected.values()) or relative != {
    'fused': [0, 0, 0, 0], 'wrong-mode': [146, 139, 302, 163], 'split': [60, 48, 44, 44]
}:
    sys.exit(1)
