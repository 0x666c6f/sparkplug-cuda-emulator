"""Run every discovered tool unittest in one of a bounded set of workers."""

import concurrent.futures
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def test_ids(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from test_ids(test)
        else:
            yield test.id()


class CompleteResult(unittest.TextTestResult):
    def __init__(self, *args):
        super().__init__(*args)
        self.passed = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed.append(test.id())


def worker(names):
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    result = unittest.TextTestRunner(resultclass=CompleteResult, verbosity=1).run(suite)
    if not result.wasSuccessful() or sorted(result.passed) != sorted(names):
        print('Tool tests failed, skipped or omitted an assigned case', file=sys.stderr)
        return 1
    return 0


def main():
    sys.path.insert(0, str(Path.cwd()))
    if sys.argv[1:2] == ['--worker'] and len(sys.argv) > 3:
        from tests import test_tools
        test_tools.coverage_registration.share(sys.argv[2], test_tools.ROOT)
        return worker(sys.argv[3:])
    if len(sys.argv) != 1:
        return 1
    names = sorted(test_ids(unittest.defaultTestLoader.loadTestsFromName('tests.test_tools')))
    if not names or len(names) != len(set(names)) or any(not name.startswith('tests.test_tools.') for name in names):
        print('Tool test discovery is empty, duplicate or invalid', file=sys.stderr)
        return 1
    workers = min(4, len(os.sched_getaffinity(0)), len(names))
    size = math.ceil(len(names) / workers)
    # Interleave the ordered methods so the expensive Coverage class is spread
    # among the workers without putting any method in more than one shard.
    shards = [names[i::workers] for i in range(workers)]
    if not all(0 < len(shard) <= size for shard in shards):
        return 1

    from tests import test_tools
    registration = test_tools.coverage_registration
    passed = True
    with tempfile.TemporaryDirectory(prefix='tool-registration-') as tmp:
        snapshot = str(Path(tmp) / 'registration.json')
        registration.write(snapshot, test_tools.ROOT, registration.baseline(test_tools.ROOT))

        def execute(shard):
            return subprocess.run([sys.executable, '-IB', __file__, '--worker', snapshot, *shard],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for i, result in enumerate(pool.map(execute, shards), 1):
                print(f'Tool tests shard {i}/{workers} ({len(shards[i - 1])} cases)')
                print(result.stdout, end='')
                passed &= result.returncode == 0
    print(f'Tool test roster count {len(names)}')
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
