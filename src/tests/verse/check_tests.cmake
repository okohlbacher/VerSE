# Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
# SPDX-License-Identifier: BSD-3-Clause
#
# Checks the sources of the tests of VerSE and of its index:
# - every section checks something (a TEST_ or VALIDATE_ macro, or NOT_TESTABLE)
# - no spectra are searched on a device without a look at how many the device did (the value of querySpectraOnGPU())
# - every class test is built
# - every section and tool test that test_names.txt lists is there, so that none is lost in a merge
#
#   cmake [-DUPDATE=ON] -P src/tests/verse/check_tests.cmake
#
# UPDATE writes test_names.txt: after sections or tests were added, renamed or removed on purpose.
cmake_policy(VERSION 3.24)
get_filename_component(tests "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(names)
set(semicolon "@") # (a ';' would split the text, and an open '[' keeps it together)

file(READ "${tests}/class_tests/openms/executables.cmake" built)
file(READ "${tests}/class_tests/openms/CMakeLists.txt" text)
string(REGEX MATCHALL "list\\(APPEND TEST_executables [^)]*\\)" text "${text}")
string(APPEND built "${text}")
file(GLOB sources "${tests}/class_tests/openms/source/VerSE*_test.cpp" "${tests}/class_tests/openms/source/FragmentIndex*_test.cpp")
foreach(source IN LISTS sources)
  get_filename_component(test "${source}" NAME_WE)
  if(NOT built MATCHES "[ \n]${test}[ \n)]")
    message(SEND_ERROR "${test} is not built.")
  endif()
  file(READ "${source}" text)
  string(REPLACE ";" "${semicolon}" text "${text}")
  string(REPLACE "[" "(" text "${text}")
  string(REPLACE "]" ")" text "${text}")
  if(text MATCHES "[\n{${semicolon}] *([A-Za-z_]+|\\([^()\n]*\\))(\\.|->)querySpectraOnGPU\\([^\n]*")
    message(SEND_ERROR "${test}: the number of spectra that the device searched is not checked:${CMAKE_MATCH_0}")
  endif()
  string(REPLACE "\nSTART_SECTION(" ";" sections "${text}")
  list(REMOVE_AT sections 0)
  foreach(section IN LISTS sections)
    string(FIND "${section}" "\nEND_SECTION" end)
    string(SUBSTRING "${section}" 0 ${end} section)
    string(REGEX MATCH "^[^\n]*" title "${section}")
    string(REGEX REPLACE "\\) *$" "" title "${title}")
    list(APPEND names "${test}: ${title}")
    if(NOT section MATCHES "TEST_[A-Z_]+ *\\(|VALIDATE_[A-Z_]+|NOT_TESTABLE")
      message(SEND_ERROR "${test}: the section '${title}' checks nothing.")
    endif()
  endforeach()
endforeach()

file(READ "${tests}/topp/CMakeLists.txt" text)
string(REGEX MATCHALL "add_test\\((NAME )?\"?TOPP_[^ \")]*VerSE[^ \")]*" tool_tests "${text}")
list(TRANSFORM tool_tests REPLACE "^.*TOPP_" "TOPP_")
list(APPEND names ${tool_tests})

if(UPDATE)
  list(JOIN names "\n" text)
  file(WRITE "${CMAKE_CURRENT_LIST_DIR}/test_names.txt" "${text}\n")
  return()
endif()
file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/test_names.txt" stored ENCODING UTF-8)
set(new ${names})
list(REMOVE_ITEM new ${stored})
foreach(name IN LISTS new)
  message(STATUS "Not listed in test_names.txt yet (-DUPDATE=ON): ${name}")
endforeach()
list(REMOVE_ITEM stored ${names})
foreach(name IN LISTS stored)
  message(SEND_ERROR "Listed in test_names.txt, but gone: ${name}")
endforeach()
