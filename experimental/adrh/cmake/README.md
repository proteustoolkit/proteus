# Building and packaging the ADRH kernel library

`package.cmake` adds install rules and an exported CMake package (`find_package(adrh)` gives `adrh::headers`, with `Kokkos::kokkos`
when the library was built with Kokkos) to `experimental/adrh/CMakeLists.txt`. It is a separate file so that `CMakeLists.txt` stays
the one description of the targets. Until `include(cmake/package.cmake)` is added to it, pass
`-DCMAKE_PROJECT_adrh_INCLUDE=<this directory>/package.cmake`.

Everything that builds the library calls the same two things, which is what the three build paths have in common:

| path | how | switch |
|---|---|---|
| `setup.py` | `python setup.py build_adrh` alone, or `PROTEUS_ADRH=1 pip install .` / `build_ext` (modules land in `proteus/adrh/`) | `PROTEUS_ADRH=1`, `ADRH_KOKKOS_PREFIX`, `ADRH_JOBS`, `ADRH_CMAKE_ARGS` |
| PETSc BuildSystem | `config/BuildSystem/config/packages/proteus.py` sets `PROTEUS_ADRH=1 ADRH_KOKKOS_PREFIX=<prefix>` for its `pip install .` when `--download-kokkos` is given (`petsc-proteus-adrh.patch`) | `--download-kokkos` |
| command line / CMake | `python cmake/build_kernels.py --prefix P [--kokkos K] [--test]`, or `cmake -S experimental/adrh -B build -DCMAKE_PROJECT_adrh_INCLUDE=...` | |

Kokkos is found through `ADRH_KOKKOS_PREFIX`, `CMAKE_PREFIX_PATH` or `$CONDA_PREFIX`. `kokkos` from conda-forge is a CUDA build on a machine
with a driver unless the CPU build is named: `kokkos=5.3.0=h36046c1_0` (build string of the CPU package).

Cache variables of `package.cmake`: `ADRH_INSTALL_PYTHONDIR`, `ADRH_STAGE_DIR` (write the modules outside the source tree),
`ADRH_INSTALL_HEADERS`. `mcorr.h` includes `proteus/equivalent_polynomials*.h`, so any source subset of the library carries them.
