# Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
# SPDX-License-Identifier: BSD-3-Clause
#
# The tests of VerSE on the GPU of this machine in one command, on Linux and Windows (CUDA) and on macOS (Metal):
#
#   ctest -DBUILD=<build folder> [-DOPTIONS="-DWITH_CUDA=ON;..."] [-DRUN_ONLY=ON] [-DLANE=nightly] -S src/tests/verse/gpu-lane.cmake
#
# configures the build folder (as it is, or with OPTIONS), builds the tests of the lane, runs them and writes
# <build folder>/<lane>-lane-<backend>-<commit>.xml (JUnit). RUN_ONLY: the folder is configured (ENABLE_VERSE_GPU_TESTS=ON) and built.
# Ends with an error if a test fails or if there is none; tests that are not run (their data are missing) are listed.
# On a cluster: as the command of a job with one device, which has the machine to itself.
if(NOT BUILD)
  message(FATAL_ERROR "-DBUILD=<build folder> is missing.")
endif()
if(NOT LANE)
  set(LANE gpu)
endif()
string(TOUPPER ${LANE} lane)
get_filename_component(CTEST_SOURCE_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
get_filename_component(CTEST_BINARY_DIRECTORY "${BUILD}" ABSOLUTE)
set(CTEST_CMAKE_GENERATOR Ninja)

ctest_start(Experimental QUIET)
if(NOT RUN_ONLY)
  ctest_configure(OPTIONS "-DENABLE_VERSE_${lane}_TESTS=ON;${OPTIONS}" RETURN_VALUE result)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "The build folder could not be configured.")
  endif()
  ctest_build(TARGET verse_gpu_tests RETURN_VALUE result)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "The tests could not be built.")
  endif()
endif()

load_cache("${CTEST_BINARY_DIRECTORY}" READ_WITH_PREFIX built_ WITH_CUDA WITH_METAL)
set(backend none)
if(built_WITH_CUDA)
  set(backend cuda)
elseif(built_WITH_METAL)
  set(backend metal)
endif()
execute_process(COMMAND git rev-parse --short=10 HEAD WORKING_DIRECTORY "${CTEST_SOURCE_DIRECTORY}" OUTPUT_VARIABLE commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
execute_process(COMMAND git status --porcelain --untracked-files=no WORKING_DIRECTORY "${CTEST_SOURCE_DIRECTORY}" OUTPUT_VARIABLE changes ERROR_QUIET)
if(NOT commit)
  set(commit unknown)
elseif(changes)
  string(APPEND commit -changed)
endif()

set(report "${CTEST_BINARY_DIRECTORY}/${LANE}-lane-${backend}-${commit}.xml")
file(REMOVE "${report}")
ctest_test(INCLUDE_LABEL "^verse-${LANE}$" OUTPUT_JUNIT "${report}" RETURN_VALUE result)

# <testcase name="..." ... status="run|fail|notrun|disabled">
set(run 0)
set(failed)
set(not_run)
if(EXISTS "${report}")
  file(STRINGS "${report}" cases REGEX "<testcase ")
  foreach(case IN LISTS cases)
    string(REGEX REPLACE ".* name=\"([^\"]*)\".*" "\\1" name "${case}")
    if(case MATCHES " status=\"run\"")
      math(EXPR run "${run} + 1")
    elseif(case MATCHES " status=\"fail\"")
      list(APPEND failed ${name})
    else()
      list(APPEND not_run ${name})
    endif()
  endforeach()
endif()
list(LENGTH failed num_failed)
list(LENGTH not_run num_not_run)
message("${report}: ${run} passed, ${num_failed} failed (${failed}), ${num_not_run} not run (${not_run})")
if(NOT result EQUAL 0 OR num_failed GREATER 0)
  message(FATAL_ERROR "The lane failed.")
elseif(run EQUAL 0)
  message(FATAL_ERROR "The lane has no test that ran: is ${CTEST_BINARY_DIRECTORY} built with ENABLE_VERSE_${lane}_TESTS=ON?")
endif()
