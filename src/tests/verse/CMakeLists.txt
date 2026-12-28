# Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
# SPDX-License-Identifier: BSD-3-Clause
#
# The lanes of the tests of VerSE (options in src/tests/CMakeLists.txt): the checks of the lanes themselves, and what a lane builds

project("OpenMS_verse_lanes" NONE)

set(_lanes)
foreach(_lane GPU NIGHTLY RELEASE)
  if(ENABLE_VERSE_${_lane}_TESTS)
    string(TOLOWER "verse-${_lane}" _label)
    list(APPEND _lanes ${_label})
  endif()
endforeach()

add_test(NAME VerSE_test_sources COMMAND ${CMAKE_COMMAND} -P "${CMAKE_CURRENT_SOURCE_DIR}/check_tests.cmake")
add_test(NAME VerSE_source COMMAND ${CMAKE_COMMAND} -P "${CMAKE_CURRENT_SOURCE_DIR}/check_source.cmake")
add_test(NAME VerSE_kernel_branches COMMAND ${CMAKE_COMMAND} -P "${CMAKE_CURRENT_SOURCE_DIR}/check_kernel_branches.cmake")
add_test(NAME VerSE_test_data COMMAND ${CMAKE_COMMAND} "-DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/test_data"
  -P "${CMAKE_CURRENT_SOURCE_DIR}/run_with_data_test.cmake")
set_tests_properties(VerSE_test_sources VerSE_source VerSE_kernel_branches VerSE_test_data PROPERTIES LABELS "${_lanes}")

# What gpu-lane.cmake builds
add_custom_target(verse_gpu_tests)
if(ENABLE_VERSE_GPU_TESTS AND ENABLE_CLASS_TESTING)
  add_dependencies(verse_gpu_tests FragmentIndex_gpu_test FragmentIndex_gpu_faults_test VerSEAlgorithm_test VerSEKernels_test VerSEParts_test VerSESearch_gpu_test)
endif()

# verse_data_test(NAME name LANE nightly|release FILES file... COMMAND ...): a test on files below VERSE_TEST_DATA, which data.sha256
# lists. If one is not there or another one than listed, the test is reported as not run.
set(VERSE_TEST_DATA "" CACHE PATH "The data of the nightly and release tests of VerSE (src/tests/verse/data.sha256)")
function(verse_data_test)
  cmake_parse_arguments(PARSE_ARGV 0 _t "" "NAME;LANE" "FILES;COMMAND")
  string(TOUPPER ${_t_LANE} _option)
  if(ENABLE_VERSE_${_option}_TESTS)
    add_test(NAME ${_t_NAME} COMMAND ${CMAKE_COMMAND} "-DDATA=${VERSE_TEST_DATA}" "-DMANIFEST=${CMAKE_CURRENT_FUNCTION_LIST_DIR}/data.sha256"
      "-DFILES=${_t_FILES}" "-DCOMMAND=${_t_COMMAND}" -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/run_with_data.cmake")
    set_tests_properties(${_t_NAME} PROPERTIES LABELS verse-${_t_LANE} SKIP_REGULAR_EXPRESSION "NOT RUN: ")
  endif()
endfunction()
