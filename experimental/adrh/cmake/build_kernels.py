"""Configure, build and install the ADRH kernel library (experimental/adrh/CMakeLists.txt) with CMake.

One driver for the paths that build it with a Python in hand: proteus's setup.py (the build_adrh step, opt in with PROTEUS_ADRH=1),
the PETSc BuildSystem package (python build_kernels.py --prefix $PREFIX), and a developer's command line. It adds
cmake/package.cmake to the project, so nothing in CMakeLists.txt changes.

    python build_kernels.py --prefix /path/to/install [--kokkos /path/to/kokkos] [--build-dir DIR] [-j N] [--test]

Environment (read when an option is not given): ADRH_KOKKOS_PREFIX, ADRH_CMAKE_ARGS (extra cmake -D options, shell-split),
ADRH_JOBS, CMAKE, CXX. The module directory is <prefix>/lib/adrh unless --python-dir says otherwise.
"""
import argparse
import os
import shlex
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)


def _run(cmd, **kw):
    sys.stderr.write('adrh: %s\n' % ' '.join(shlex.quote(c) for c in cmd))
    subprocess.run(cmd, check=True, **kw)


def build(prefix, python_dir=None, build_dir=None, kokkos=None, jobs=None, python=None, extra=(), test=False, stage=None):
    """Build and install; returns the directory the Python modules were installed in.

    prefix      CMAKE_INSTALL_PREFIX (headers, the exported package, bench_kokkos)
    python_dir  where the modules go: absolute, or relative to prefix (default lib/adrh)
    kokkos      a Kokkos install prefix when it is not on CMAKE_PREFIX_PATH / $CONDA_PREFIX
    test        run ctest in the build directory (the modules are written beside the sources for it, so not with stage)
    stage       write the modules here, not into the source tree, while building (setup.py uses this)
    """
    cmake = os.environ.get('CMAKE', 'cmake')
    python = python or sys.executable
    build_dir = os.path.abspath(build_dir or os.path.join(prefix, 'build-adrh'))
    jobs = str(jobs or os.environ.get('ADRH_JOBS') or os.cpu_count() or 1)
    kokkos = kokkos or os.environ.get('ADRH_KOKKOS_PREFIX')
    args = [cmake, '-S', SOURCE, '-B', build_dir, '-DCMAKE_BUILD_TYPE=Release',
            '-DCMAKE_PROJECT_adrh_INCLUDE=' + os.path.join(HERE, 'package.cmake'),
            '-DCMAKE_INSTALL_PREFIX=' + prefix, '-DPython_EXECUTABLE=' + python]
    if python_dir:
        args.append('-DADRH_INSTALL_PYTHONDIR=' + python_dir)
    if stage:
        args.append('-DADRH_STAGE_DIR=' + stage)
    if kokkos:
        args.append('-DCMAKE_PREFIX_PATH=' + kokkos)
    if shutil.which('ninja'):
        args += ['-G', 'Ninja']
    args += list(extra) + shlex.split(os.environ.get('ADRH_CMAKE_ARGS', ''))
    _run(args)
    _run([cmake, '--build', build_dir, '-j', jobs])
    if test:
        _run(['ctest', '--test-dir', build_dir, '--output-on-failure', '-j', '4'])
    _run([cmake, '--install', build_dir])
    d = python_dir or 'lib/adrh'
    return d if os.path.isabs(d) else os.path.join(prefix, d)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--prefix', required=True)
    p.add_argument('--python-dir')
    p.add_argument('--build-dir')
    p.add_argument('--kokkos')
    p.add_argument('-j', '--jobs', type=int)
    p.add_argument('--test', action='store_true')
    p.add_argument('--stage')
    p.add_argument('cmake_args', nargs='*', help='extra -D options for cmake')
    a = p.parse_args(argv)
    print(build(a.prefix, a.python_dir, a.build_dir, a.kokkos, a.jobs, extra=a.cmake_args, test=a.test, stage=a.stage))


if __name__ == '__main__':
    main()
