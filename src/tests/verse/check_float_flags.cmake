# Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
# SPDX-License-Identifier: BSD-3-Clause
#
# Checks that no compiler of VerSE makes one operation of a product and a sum (a fused multiply-add rounds once, not twice) or reorders
# sums: only then the CPU and every device compute the same m/z and find the same candidates.
#
#   cmake [-DCXX_OPTIONS=... -DCUDA_OPTIONS=... -DMETAL_OPTIONS=...] -P src/tests/verse/check_float_flags.cmake
#
# The options: those of the targets of a build. Without them, only the sources and CMake files are read.
cmake_policy(VERSION 3.24)
get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)

function(require file count expression)
  file(READ "${root}/${file}" text)
  string(REPLACE ";" "," text "${text}") # (else it splits the matches)
  string(REGEX MATCHALL "${expression}" found "${text}")
  list(LENGTH found n)
  if(NOT n EQUAL count)
    message(SEND_ERROR "${file}: '${expression}' is there ${n} times, not ${count}.")
  endif()
endfunction()

require(cmake/compiler_flags.cmake 2 "\n *-ffp-contract=off") # (GCC, Clang; MSVC does not contract with /fp:precise, its default)
require(src/openms/CMakeLists.txt 1 "target_compile_options\\(OpenMS_GPU PRIVATE -fmad=false\\)")
require(src/openms/CMakeLists.txt 1 "target_compile_options\\(OpenMS_GPU PRIVATE [^)]*-ffp-contract=off\\)")
require(src/openms/source/ANALYSIS/ID/GPU/metal/FragmentCounter.metal 1 "float2 windowBounds\\([^)]*\\)\n{\n#pragma METAL fp contract\\(off\\)")
set(host src/openms/source/ANALYSIS/ID/GPU/FragmentCounterMetal.mm)
file(READ "${root}/${host}" text)
string(REGEX MATCHALL "newLibraryWithSource" libraries "${text}")
list(LENGTH libraries libraries)
require(${host} ${libraries} "mathMode = MTLMathModeSafe,")
require(${host} ${libraries} "fastMathEnabled = NO,")

foreach(options "CXX_OPTIONS:-ffp-contract=off" "CUDA_OPTIONS:-fmad=false" "METAL_OPTIONS:-ffp-contract=off")
  string(REPLACE ":" ";" options "${options}")
  list(GET options 0 name)
  list(GET options 1 flag)
  if(DEFINED ${name})
    if(NOT " ${${name}} " MATCHES " ${flag} " OR "${${name}}" MATCHES "-ffast-math|-Ofast|-fmad=true|-ffp-contract=(fast|on)|/fp:fast")
      message(SEND_ERROR "${name} of this build: ${${name}}")
    endif()
  endif()
endforeach()
