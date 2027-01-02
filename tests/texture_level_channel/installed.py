"""installed.py REFERENCE BUILD_DIR [CONFIG], or installed.py REFERENCE --prefix INSTALLED: check.py with an emulator that is installed, moved to another place, and used from there."""
import argparse, os, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def quiet(*command):
    subprocess.run([str(word) for word in command], check=True, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('reference', type=Path)
    parser.add_argument('build', nargs='?', type=Path)
    parser.add_argument('config', nargs='?', default='')
    parser.add_argument('--prefix', type=Path)
    options = parser.parse_args()
    if bool(options.build) == bool(options.prefix):
        parser.error('a build directory or --prefix')
    with tempfile.TemporaryDirectory(prefix='texture-level-channel-') as tmp:
        work = Path(tmp).resolve()
        package, out = options.prefix and options.prefix.resolve(), work / 'build'
        if not package:
            first, package = work / 'first', work / 'moved' / 'package'
            quiet('cmake', '--install', options.build.resolve(), '--prefix', first, *(['--config', options.config] if options.config else []))
            package.parent.mkdir()
            shutil.move(first, package)
            quiet(sys.executable, '-IB', ROOT / 'tools' / 'check_core.py', '--package', package)
        cache = [f'-DCMAKE_CXX_COMPILER_LAUNCHER={os.environ["SCCACHE"]}'] if os.environ.get('SCCACHE') else []
        quiet('cmake', '-S', HERE / 'consumer', '-B', out, f'-DCMAKE_BUILD_TYPE={options.config or "Release"}', f'-DCMAKE_PREFIX_PATH={package}', *cache)
        quiet('cmake', '--build', out, '--parallel', '2')
        # Every header of the emulator is that of the package.
        used = [Path(word).resolve() for file in (out / 'CMakeFiles' / 'level_channel_replay.dir').rglob('*.d') for word in file.read_text().replace('\\\n', ' ').split() if word.startswith('/')]
        if any(ROOT / 'emu' in p.parents for p in used) or not any(package in p.parents for p in used):
            sys.exit('the replay is not built with the package alone')
        done = subprocess.run([sys.executable, '-IB', str(HERE / 'check.py'), str(out / 'level_channel_replay'), str(options.reference.resolve())])
    if done.returncode:
        sys.exit(done.returncode)
    print('on a moved package')


if __name__ == '__main__':
    main()
