# Packaging for the ADRH kernel library: install rules and an exported CMake package that the three ways of building it share
# (setup.py's build_adrh step, scikit-build-core, and the PETSc BuildSystem package). It adds nothing to the build itself.
#
# Include it from the project's CMakeLists.txt after the targets are declared (or anywhere: the work is deferred to the end of the
# directory):
#
#   include(cmake/package.cmake)
#
# or without touching CMakeLists.txt, which is how it is used until that line is there:
#
#   cmake -S experimental/adrh -B build -DCMAKE_PROJECT_adrh_INCLUDE=$PWD/experimental/adrh/cmake/package.cmake
#
# Cache variables (all optional):
#   ADRH_INSTALL_PYTHONDIR  where the Python modules (adrh_proto, adrh_gen, adrh_kokkos) install, relative to CMAKE_INSTALL_PREFIX or
#                           absolute (default lib/adrh; setup.py gives <build_lib>/proteus/adrh, scikit-build-core the wheel's package)
#   ADRH_STAGE_DIR          if set, the modules are written here instead of beside the sources (a read-only or sdist source tree);
#                           ctest finds them there (CMake >= 3.22 adds it to each test's PYTHONPATH)
#   ADRH_INSTALL_HEADERS    install the headers and the exported package adrh::headers (default ON)
include_guard(GLOBAL)

set(ADRH_INSTALL_PYTHONDIR "lib/adrh" CACHE STRING "install directory of the adrh Python modules")
set(ADRH_STAGE_DIR "" CACHE PATH "write the Python modules here instead of beside the sources")
option(ADRH_INSTALL_HEADERS "install the kernel headers and the exported package adrh::headers" ON)

set(_ADRH_PACKAGE_DIR "${CMAKE_CURRENT_LIST_DIR}")

function(adrh_package_install)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)
  set(src "${CMAKE_SOURCE_DIR}")
  set(modules "")
  foreach(t adrh_proto adrh_gen adrh_kokkos)
    if(TARGET ${t})
      list(APPEND modules ${t})
    endif()
  endforeach()
  foreach(t ${modules})
    # an installed module finds Kokkos's shared libraries again without the build tree's RPATH
    set_target_properties(${t} PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)
    if(ADRH_STAGE_DIR)
      set_target_properties(${t} PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${ADRH_STAGE_DIR}"
        LIBRARY_OUTPUT_DIRECTORY_RELEASE "${ADRH_STAGE_DIR}" LIBRARY_OUTPUT_DIRECTORY_DEBUG "${ADRH_STAGE_DIR}")
    endif()
  endforeach()
  if(ADRH_STAGE_DIR AND NOT CMAKE_VERSION VERSION_LESS 3.22)
    # the tests find the modules beside the sources unless told otherwise
    get_directory_property(adrh_tests TESTS)
    foreach(t ${adrh_tests})
      set_property(TEST ${t} APPEND PROPERTY ENVIRONMENT_MODIFICATION "PYTHONPATH=path_list_append:${ADRH_STAGE_DIR}")
    endforeach()
  endif()
  install(TARGETS ${modules} LIBRARY DESTINATION "${ADRH_INSTALL_PYTHONDIR}" COMPONENT python)
  if(TARGET bench_kokkos)
    set_target_properties(bench_kokkos PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)
    install(TARGETS bench_kokkos RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT tools)
  endif()

  if(NOT ADRH_INSTALL_HEADERS)
    return()
  endif()
  # the kernel and functor headers are the library: a C++ driver includes them and instantiates them with its own functors
  file(GLOB headers RELATIVE "${src}" "${src}/*.h")
  set(inc_dir "${CMAKE_INSTALL_INCLUDEDIR}/adrh")
  install(FILES ${headers} DESTINATION "${inc_dir}" COMPONENT headers)
  add_library(adrh_headers INTERFACE)
  add_library(adrh::headers ALIAS adrh_headers)
  target_include_directories(adrh_headers INTERFACE "$<BUILD_INTERFACE:${src}>" "$<INSTALL_INTERFACE:${inc_dir}>")
  target_compile_features(adrh_headers INTERFACE cxx_std_17)
  if(TARGET Kokkos::kokkos)
    target_compile_features(adrh_headers INTERFACE cxx_std_20)
    target_link_libraries(adrh_headers INTERFACE Kokkos::kokkos)
  endif()
  if(ADRH_BITWISE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(adrh_headers INTERFACE -ffp-contract=off)
  endif()
  install(TARGETS adrh_headers EXPORT adrhTargets COMPONENT headers)
  install(EXPORT adrhTargets NAMESPACE adrh:: DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/adrh" COMPONENT headers)

  set(ADRH_HAS_KOKKOS ${Kokkos_FOUND})
  set(ADRH_KOKKOS_VERSION "${Kokkos_VERSION}")
  set(ADRH_PYTHON_DIR "${ADRH_INSTALL_PYTHONDIR}")
  configure_package_config_file("${_ADRH_PACKAGE_DIR}/adrhConfig.cmake.in" "${CMAKE_BINARY_DIR}/adrhConfig.cmake"
                                INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/adrh")
  write_basic_package_version_file("${CMAKE_BINARY_DIR}/adrhConfigVersion.cmake" VERSION 0.1.0 COMPATIBILITY SameMajorVersion)
  install(FILES "${CMAKE_BINARY_DIR}/adrhConfig.cmake" "${CMAKE_BINARY_DIR}/adrhConfigVersion.cmake"
          DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/adrh" COMPONENT headers)
endfunction()

# the targets exist once the directory has been processed
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL adrh_package_install)
