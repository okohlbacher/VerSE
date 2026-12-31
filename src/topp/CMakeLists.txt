# Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
# SPDX-License-Identifier: BSD-3-Clause
# --------------------------------------------------------------------------
# $Maintainer: Stephan Aiche, Chris Bielow $
# $Authors: Andreas Bertsch, Chris Bielow, Stephan Aiche $
# --------------------------------------------------------------------------

project("OpenMS_TOPP")

# --------------------------------------------------------------------------
# OpenMS' TOPP tools

# add all the tools. We support two modes
# 1. either as single MyToolName.cpp file
# 2. via a subfolder MyToolName/ with MyToolName/MyToolName.cpp and (optionally) additional header/source files
# executables.cmake declares each tool with openms_topp_tool(), which appends to TOPP_TOOLS
# and records its category; the registry is generated from those declarations in
# src/CMakeLists.txt once the GUI tools have been declared too.
include(executables.cmake)
foreach(i ${TOPP_TOOLS})  
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${i})
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/${i})
#[[
# CMakeLists.txt in the subdirectory for MyToolName could look like this:
cmake_minimum_required(VERSION 3.15 FATAL_ERROR)
project(NameOfTheTool)

# allow building separately from OpenMS
if(NOT TARGET OpenMS::OpenMS_CLI)
  find_package(OpenMS CONFIG REQUIRED)
endif()

set(tool_sources
  additional_file1.cpp
  additional_file2.cpp
  additional_header1.h
  additional_header2.h
)
add_executable(${PROJECT_NAME} ${PROJECT_NAME}.cpp ${tool_sources}) # Add the main cpp file and additional files
target_link_libraries(${PROJECT_NAME} OpenMS::OpenMS_CLI) # Link the executable with the TOPP tool framework (which brings OpenMS::OpenMS)
if(COMMAND openms_add_executable_compiler_flags) # not defined when building this tool standalone
  openms_add_executable_compiler_flags(${PROJECT_NAME})
endif()
#]] 
  else()
    add_executable(${i} ${i}.cpp)
    target_link_libraries(${i} OpenMS_CLI)
    openms_add_executable_compiler_flags(${i})
  endif()  
  openms_link_mimalloc(${i}) # WITH_MIMALLOC on Windows, otherwise a no-op

  # we also want to install each topp tool
  install_tool(${i})
  if (OPENMP_FOUND AND NOT MSVC)
    set_target_properties(${i} PROPERTIES LINK_FLAGS ${OpenMP_CXX_FLAGS})
  endif()
endforeach(i)

# The FLASH tools allocate from many threads at once. On Windows the default process heap serializes such allocations on one lock,
# so most threads wait (FLASHTnT kept 2-4 of 12 threads busy with large databases); the segment heap does not. MSVC merges this
# manifest into the tools' default manifest. Output is unchanged; only the allocator differs.
if(MSVC)
  foreach(i FLASHDeconv FLASHTnT FLASHAnnotator)
    if(TARGET ${i})
      target_sources(${i} PRIVATE ${OPENMS_HOST_DIRECTORY}/cmake/Windows/FLASH_segment_heap.manifest)
    endif()
  endforeach(i)
endif()

# The threads of MSVC's OpenMP runtime spin while they wait, unless OMP_WAIT_POLICY is PASSIVE at the moment vcomp140.dll is loaded.
# VerSE's main() sets it, so the DLL has to be loaded at its first use, by all modules of the process that import it. Not with
# pyOpenMS: a delay-loaded DLL is not looked for in the folder of its package.
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND OPENMP_FOUND AND NOT PYOPENMS AND NOT OPENMS_USE_INSTALLED_LIBRARY)
  foreach(i OpenMS OpenMS_CLI VerSE)
    target_link_options(${i} PRIVATE /DELAYLOAD:vcomp140$<$<CONFIG:Debug>:d>.dll /DEFAULTLIB:delayimp)
  endforeach(i)
endif()

# On Linux, VerSE allocates through jemalloc if its static library is installed (its options, and why: VerSE.cpp). In the executable, its malloc
# is that of all libraries of the process, too; libOpenMS itself is not linked to it, as Python and the other tools load that.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT ADDRESS_SANITIZER AND TARGET VerSE)
  find_library(JEMALLOC_STATIC_LIBRARY NAMES libjemalloc_pic.a libjemalloc.a)
  mark_as_advanced(JEMALLOC_STATIC_LIBRARY)
  if(JEMALLOC_STATIC_LIBRARY)
    message(STATUS "VerSE allocates through jemalloc (${JEMALLOC_STATIC_LIBRARY})")
    target_link_libraries(VerSE "$<LINK_LIBRARY:WHOLE_ARCHIVE,${JEMALLOC_STATIC_LIBRARY}>")
    target_compile_definitions(VerSE PRIVATE VERSE_JEMALLOC)
    set_property(GLOBAL PROPERTY OPENMS_JEMALLOC_ACTIVE TRUE) # its license (cmake/third_party_licenses.cmake)
  endif()
endif()

# special requirements of some tools
# FuzzyDiff wraps the FuzzyStringComparator, which lives in the (static) class-test framework library
target_link_libraries(FuzzyDiff OpenMSTestFramework)

# collection target
add_custom_target(TOPP)
add_dependencies(TOPP ${TOPP_TOOLS})

openms_doc_path("${PROJECT_SOURCE_DIR}")

# Boost used directly by these implementation/test translation units. Tools that live in
# their own directory resolve Boost in their own CMakeLists instead, so that they still
# build standalone against an installed OpenMS SDK.
foreach(_boost_consumer IN ITEMS
  Digestor
  FeatureFinderMultiplex
  FileInfo
  FileMerger
  MSGFPlusAdapter
  MSstatsConverter
  MaRaClusterAdapter
  PercolatorAdapter
  SageAdapter
  TextExporter
)
  if(TARGET ${_boost_consumer})
    target_link_libraries(${_boost_consumer} Boost::boost)
  endif()
endforeach()
unset(_boost_consumer)
