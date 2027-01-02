"""Private registration fixtures for the coverage tool tests."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import coverage


configure = coverage.registration
_shared = None


def write(path, root, registration):
    folders, ran, commands = registration
    value = {'root': str(root), 'folders': {name: sorted(values) for name, values in folders.items()},
             'ran': sorted(ran), 'commands': commands}
    Path(path).write_text(json.dumps(value, sort_keys=True))


def read(path, root):
    value = json.loads(Path(path).read_text())
    if value['root'] != str(root) or not value['folders'] or value['folders'].keys() != value['commands'].keys():
        raise ValueError('registration fixture does not match test root or roster')
    return ({name: frozenset(items) for name, items in value['folders'].items()},
            frozenset(value['ran']), {name: tuple(args) for name, args in value['commands'].items()})


def share(path, root):
    global _shared
    _shared = read(path, root)


def baseline(root):
    return configure(root) if _shared is None else _shared


def add(registration, name, source):
    folders, ran, commands = registration
    assert name not in folders
    return (folders | {name: frozenset({str(Path(source).parent)})}, ran | {source},
            commands | {name: (f'<build>/{name}',)})


def remove(registration, name):
    folders, ran, commands = registration
    assert name in folders and name in commands
    return ({n: value for n, value in folders.items() if n != name}, ran,
            {n: value for n, value in commands.items() if n != name})


def command(directory, root, registration, tool, *args):
    path = directory / 'registration.json'
    write(path, root, registration)
    return [sys.executable, '-IB', str(Path(__file__).resolve()), str(path), str(root), str(tool), *args]


if __name__ == '__main__':
    # This entry point exists only under tests/. The production CLIs still
    # configure their own real registration, with no external map option.
    from unittest import mock
    path, root, tool, *args = sys.argv[1:]
    registration = read(path, root)
    tool = Path(tool).resolve()
    if tool.name == 'coverage_bindings.py':
        import coverage_bindings as module
    elif tool.name == 'coverage.py':
        module = coverage
    else:
        raise ValueError('unsupported coverage test CLI')
    sys.argv = [str(tool), *args]
    with mock.patch.object(coverage, 'registration', side_effect={Path(root): registration}.__getitem__):
        sys.exit(module.main())
