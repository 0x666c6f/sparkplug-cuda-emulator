# SPDX-License-Identifier: Apache-2.0
"""C++ leaves the order of a function's arguments unspecified: GCC for aarch64 (and the GB10 builds) takes them from
the left, GCC for x86-64 from the right. A probe that passes two calls with effects, or a call that writes &x next to
a read of x, as arguments of one call can print another line on x86 than the capture (#1254, #1313 and #1140 did).

This check reads the probes of the driver and runtime folders listed in folders.txt and refuses such a call, unless
exempt.json lists the statement with the GB10 measurement that showed both orders give the capture. Self-test: the
three statements that failed on x86 have to be refused, and their sequenced forms accepted.
"""
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# Calls that only read: an argument with nothing else is not an effect.
PURE = {'sizeof', 'alignof', 'decltype', 'offsetof', 'static_cast', 'reinterpret_cast', 'const_cast', 'int', 'unsigned',
        'long', 'bool', 'char', 'size_t', 'uint64_t', 'uintptr_t', 'CUdeviceptr', 'dim3', 'where', 'name', 'ptr', 'dev',
        'content', 'status', 'memcmp', 'strcmp'}
# Member functions that only read, when called as x.f() or x->f().
PURE_MEMBERS = {'c_str', 'data', 'size', 'at', 'load', 'empty', 'begin', 'end', 'cbegin', 'cend', 'guarded'}
KEYWORDS = {'if', 'while', 'for', 'switch', 'return', 'sizeof'}


def blank(match):
    return re.sub(r'[^\n]', ' ', match.group())


def strip(src):
    """Comments and literals become blanks of the same length, so offsets and lines stay."""
    src = re.sub(r'//[^\n]*', blank, src)
    src = re.sub(r'/\*.*?\*/', blank, src, flags=re.S)
    return re.sub(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'', lambda m: '"' + ' ' * (len(m.group()) - 2) + '"', src)


def arguments(s, i):
    depth, start, out = 0, i, []
    for j in range(i, len(s)):
        c = s[j]
        if c in '([{':
            depth += 1
        elif c in ')]}':
            if depth == 0:
                out.append(s[start:j])
                return out
            depth -= 1
        elif c == ',' and depth == 0:
            out.append(s[start:j])
            start = j + 1
    return out


def effects(arg):
    """Calls in an argument that may change state. A lambda is not run there."""
    if arg.lstrip().startswith('['):
        return []
    return [m.group(2) for m in re.finditer(r'(\.|->)?\s*\b([A-Za-z_]\w*)\s*\(', arg)
            if not pure(m.group(2), m.group(1))]


def pure(name, member):
    return name in KEYWORDS or name in PURE or (member and name in PURE_MEMBERS)


def findings(text):
    s, out = strip(text), []
    for m in re.finditer(r'(\.|->)?\s*\b([A-Za-z_]\w*)\s*\(', s):
        if pure(m.group(2), m.group(1)):
            continue
        args = arguments(s, m.end())
        if len(args) < 2:
            continue
        with_effects = [a for a in args if effects(a)]
        why = None
        if len(with_effects) >= 2:
            why = 'two calls with effects: ' + ', '.join(effects(a)[0] for a in with_effects)
        else:
            for a in with_effects:
                for v in re.findall(r'&\s*([A-Za-z_]\w*)', a):
                    if any(re.search(r'(?<![\w&.>])' + v + r'\b(?!\s*\()', b) for b in args if b is not a):
                        why = f'a call writes &{v} and another argument reads {v}'
        if why:
            line = s.count('\n', 0, m.start(2)) + 1
            end = s.find(';', m.end())
            statement = ' '.join(text[m.start(2):end + 1].split())
            out.append((line, why, statement))
    # one finding per statement: the outer call
    seen, result = set(), []
    for line, why, statement in out:
        if not any(statement in other for _, _, other in out if other != statement) and statement not in seen:
            seen.add(statement)
            result.append((line, why, statement))
    return result


BAD = [  # the statements that failed on hosted x86 (jobs 164114923534, 164115020944, 164123000627)
    'void f() { printf(" end %d changed %d\\n", end(s[1]), changed()); }',
    'void f() { show("first_zero", cudaChooseDevice(&d, &p), d); }',
    'void f() { printf("write %d %d %d %d\\n", cuMemsetD8(W, 0x5a, 2 * G), cuMemcpyHtoD(W + 2 * G - 8, in, 8), '
    'cuMemcpyDtoD(other, W + 2 * G - 12, 12), cuMemsetD32(W, 7, 1)); }',
    # both orders measured on a GB10 (gpuq job 2514): left to right prints "A B", right to left "A A"
    'void f() { printf("others after a reset %d %d %s %s\\n", cuStreamSynchronize(streams[0]), cuEventQuery(events[1]), '
    'context_of(memory[0]).c_str(), context_of(memory[1]).c_str()); }',
]
GOOD = [  # the same, sequenced as on main
    'void f() { const int ended = end(s[1]); printf(" end %d changed %d\\n", ended, changed()); }',
    'void f() { const cudaError_t r = cudaChooseDevice(&d, &p); show("first_zero", r, d); }',
    'void f() { const int fill = cuMemsetD8(W, 0x5a, 2 * G); const int first = cuMemsetD32(W, 7, 1); '
    'printf("write %d %d\\n", fill, first); }',
    'void f() { run("lambda", [&] { return cuMemsetD8(to, 1, 16); }, [&] { return cuMemFree(to); }); }',
]


def main():
    for snippet in BAD:
        if not findings(snippet):
            sys.exit(f'self-test: not refused: {snippet}')
    for snippet in GOOD:
        if findings(snippet):
            sys.exit(f'self-test: refused: {snippet} {findings(snippet)}')
    exempt = json.loads((HERE / 'exempt.json').read_text())
    allowed = {(e['file'], e['statement']) for e in exempt['statements']}
    folders = [l.strip() for l in (HERE / 'folders.txt').read_text().splitlines() if l.strip() and not l.startswith('#')]
    files, bad, used = 0, [], set()
    for folder in folders:
        directory = ROOT / folder
        if not directory.is_dir():
            sys.exit(f'folders.txt names {folder}, which is not a folder')
        for path in sorted(list(directory.glob('*.cpp')) + list(directory.glob('*.cu'))):
            files += 1
            rel = path.relative_to(ROOT).as_posix()
            for line, why, statement in findings(path.read_text(encoding='utf-8')):
                if (rel, statement) in allowed:
                    used.add((rel, statement))
                else:
                    bad.append(f'{rel}:{line}: {why}\n    {statement[:200]}')
    stale = sorted(allowed - used)
    if stale:
        sys.exit('exempt.json lists statements that are no longer there:\n' + '\n'.join(f'  {f}: {s[:120]}' for f, s in stale))
    if bad:
        sys.exit('the order of these arguments is unspecified, and x86 takes them from the right; call each in its own '
                 'statement:\n' + '\n'.join(bad))
    print(f'{files} probes in {len(folders)} folders: no call depends on the order of its arguments '
          f'({len(used)} statements exempt, each measured in both orders on a GB10); self-test {len(BAD)} refused, {len(GOOD)} accepted')


main()
