# Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
# SPDX-License-Identifier: BSD-3-Clause
#
# Checks the code of VerSE for what no test of the results finds on one machine:
# - no new critical section or OpenMP lock: one name is one lock for the whole process, where all files queue up
# - no new use of std::hash, no new loop over an unordered container, no new container ordered by addresses: the order, and with it a
#   result, can differ between platforms and runs
# - file names become paths only through to_path(): a narrow string is not UTF-8 on Windows
# - every hook and every fault for the tests (FragmentIndex::GPUTestHooks_) is read by the code and used by a test
#
#   cmake -P src/tests/verse/check_source.cmake
#
# The lists below name what there is on purpose. An entry that is not needed any more is only reported.
cmake_policy(VERSION 3.24)
get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(id "${root}/src/openms/source/ANALYSIS/ID")
set(include "${root}/src/openms/include/OpenMS/ANALYSIS/ID")
set(format "${root}/src/openms/source/FORMAT")
file(GLOB core "${id}/VERSE/*.cpp" "${id}/VERSE/*.h" "${id}/GPU/*.*" "${include}/VERSE/*.h" "${id}/FragmentIndex.cpp" "${include}/FragmentIndex.h"
  "${id}/Percolator.cpp" "${root}/src/topp/VerSE.cpp")
set(readers "${format}/MzPeakFile.cpp" "${format}/BrukerTimsFile.cpp" "${format}/HANDLERS/MzMLHandler.cpp")

# The text of FILE without what CMake's lists cannot hold ( ; [ ] ) and without comments
function(read_code FILE OUT)
  file(READ "${FILE}" text)
  string(REPLACE ";" "@" text "${text}")
  string(REPLACE "[" "(" text "${text}")
  string(REPLACE "]" ")" text "${text}")
  string(REGEX REPLACE "//[^\n]*" "" text "${text}")
  set(${OUT} "${text}" PARENT_SCOPE)
endfunction()

# Every entry of FOUND has to be in ALLOWED, as often as it is found
function(compare WHAT FOUND ALLOWED)
  foreach(entry IN LISTS FOUND)
    list(FIND ALLOWED "${entry}" i)
    if(i EQUAL -1)
      message(SEND_ERROR "${WHAT}: ${entry}")
    else()
      list(REMOVE_AT ALLOWED ${i})
    endif()
  endforeach()
  foreach(entry IN LISTS ALLOWED)
    message(STATUS "Not needed any more in the lists of check_source.cmake: ${entry}")
  endforeach()
endfunction()

set(critical)
set(order)
set(paths)
foreach(file IN LISTS core readers)
  get_filename_component(name "${file}" NAME)
  read_code("${file}" text)
  string(REGEX MATCHALL "#pragma omp critical[^\n]*|omp_(init|set|test)_(nest_)?lock" found "${text}")
  list(TRANSFORM found REPLACE "^#pragma omp critical *" "")
  foreach(entry IN LISTS found)
    list(APPEND critical "${name}: ${entry}")
  endforeach()
  string(REGEX MATCHALL "(filesystem::path( +[A-Za-z_]+)?|fstream( +[A-Za-z_]+)?|\\.open)( *= *|\\(|{)[^\n@]+" found "${text}")
  list(FILTER found EXCLUDE REGEX "to_path\\(|= *std::filesystem::|cacheKey|\\(\"|path\\(\\)")
  foreach(entry IN LISTS found)
    list(APPEND paths "${name}: ${entry}")
  endforeach()
  if(file IN_LIST core)
    string(REGEX MATCHALL "std::hash<|std::(unordered_)?(map|set)<[^,<>()\n]*\\*[,>]" found "${text}")
    # ponytail: only containers declared in the same file; a loop over a member of a class in a header is not seen
    string(REGEX MATCHALL "unordered_(map|set)<[^\n@]*>[&*]? +[A-Za-z_]+" names "${text}")
    list(TRANSFORM names REPLACE "^.* " "")
    list(REMOVE_DUPLICATES names)
    foreach(container IN LISTS names)
      string(REGEX MATCHALL "for \\([^@\n]*: \\*?${container}(\\([^()\n]*\\))?\\)" loops "${text}")
      list(APPEND found ${loops})
    endforeach()
    foreach(entry IN LISTS found)
      list(APPEND order "${name}: ${entry}")
    endforeach()
  endif()
endforeach()

set(allowed
  "FragmentIndex.cpp: (FragmentIndex_max_mz)"
  "FragmentIndex.cpp: (FragmentIndex_sortBinnedFragmentsByMz)"
  "FragmentIndex.cpp: (FragmentIndex_sortPackedEntries)"
  "FragmentIndex.cpp: (FragmentIndex_sortPackedEntries)"
  "FragmentIndex.cpp: (FragmentIndex_sortAndBucketBinnedFragments)"
  "FragmentIndex.cpp: (FragmentIndex_longest)"
  "Percolator.cpp: (percolator_oof_score_error)"
  "Percolator.cpp: (Percolator_rescore_extracted)"
  "VerSEHits.cpp: (peptide_ids_access)"
  "VerSEImpl.h: (VerSEAlgorithm_firstError)"
  "VerSELoading.cpp: (VerSEAlgorithm_loadFASTA)"
  "VerSELoading.cpp: (VerSEAlgorithm_loadMzMLChunked)"
  "VerSEPooling.cpp: (VerSEPooling_charges)"
  "VerSEReport.cpp: (VerSEAlgorithm_calibration_error)"
  "VerSERescoring.cpp: (VerSEAlgorithm_filter_hits_error)"
  "VerSESpectra.cpp: (VerSEAlgorithm_preprocessing_error)"
  "VerSE.cpp: (VerSE_predictPSMSpectra)"
  "MzPeakFile.cpp: (MzPeakFile_error)"
  "MzPeakFile.cpp: (MzPeakFile_reader)"
  "BrukerTimsFile.cpp: (BrukerTimsFile_RawFrameReader)"
  "BrukerTimsFile.cpp: (BrukerTimsFile_DIAStreamingDecode)"
  "BrukerTimsFile.cpp: (BrukerTimsFile_DDADecode)"
  "MzMLHandler.cpp: (MZMLErrorHandling)"
  "MzMLHandler.cpp: (MZMLErrorHandling)"
  "MzMLHandler.cpp: "
  "MzMLHandler.cpp: (OPENMS_MzMLHandler_write_error)")
compare("A new critical section or lock" "${critical}" "${allowed}")

set(allowed
  "FragmentIndex.cpp: std::hash<" # finds equal sequences
  "FragmentIndex.cpp: std::hash<" # finds equal sequences
  "Percolator.cpp: std::hash<" # finds equal peptides
  "Percolator.cpp: std::unordered_map<const P::PSMDescription*," # looked up only
  "Percolator.cpp: for (const auto& required : known_keys)" # which missing key an error names
  "Percolator.cpp: for (size_t i : pids_touched)" # each is sorted on its own
  "VerSEAlgorithm.h: std::hash<" # (this one and the next four: parts of a table, or equal strings)
  "VerSEProteins.cpp: std::hash<"
  "VerSEHits.cpp: std::hash<"
  "VerSEReport.cpp: std::hash<"
  "VerSEScoring.cpp: std::hash<"
  "VerSEPooling.cpp: for (const std::string& accession : referenced)" # the rows are sorted afterwards
  "VerSEPooling.cpp: for (const std::string& accession : kept)")
compare("A new order that can differ between platforms or runs" "${order}" "${allowed}")

compare("A path from a narrow string, not from to_path()" "${paths}"
  "MzPeakFile.cpp: fstream in(p, std::ios::binary);VerSE.cpp: fstream(probe / path.filename()).close()") # (p, probe and path are paths)

# The hooks and faults for the tests
file(GLOB tests "${root}/src/tests/class_tests/openms/source/VerSE*" "${root}/src/tests/class_tests/openms/source/FragmentIndex*"
  "${root}/src/tests/class_tests/openms/include/OpenMS/VerSE*")
set(tests_text)
foreach(file IN LISTS tests)
  read_code("${file}" text)
  string(APPEND tests_text "${text}")
endforeach()
set(code)
foreach(file IN LISTS core)
  if(NOT file MATCHES "FragmentIndex\\.h$")
    read_code("${file}" text)
    string(APPEND code "${text}")
  endif()
endforeach()
read_code("${include}/FragmentIndex.h" text)
if(NOT text MATCHES "struct GPUTestHooks_[ \n]*{([^}]*({[^}]*}[^}]*)*)}@")
  message(FATAL_ERROR "FragmentIndex::GPUTestHooks_ was not found.")
endif()
string(REGEX MATCHALL "[A-Za-z_]+( = [^@]*)?@" hooks "${CMAKE_MATCH_1}")
list(TRANSFORM hooks REPLACE "( =.*)?@$" "")
foreach(hook IN LISTS hooks)
  if(NOT code MATCHES "\\.${hook}[^A-Za-z0-9_]")
    message(SEND_ERROR "The hook ${hook} is not read by the code.")
  endif()
  if(NOT tests_text MATCHES "\\.${hook}[^A-Za-z0-9_]")
    message(SEND_ERROR "The hook ${hook} is not used by a test.")
  endif()
endforeach()
string(REGEX MATCHALL "fault == \"[a-z0-9_]+\"" faults "${code}")
list(TRANSFORM faults REPLACE "^fault == " "")
list(REMOVE_DUPLICATES faults)
foreach(fault IN LISTS faults)
  if(NOT tests_text MATCHES "${fault}")
    message(SEND_ERROR "The fault ${fault} (GPUTestHooks_::index_fault) is not used by a test.")
  endif()
endforeach()
string(REGEX MATCHALL "index_fault = \"[a-z_][a-z0-9_]*\"" used "${tests_text}") # (a number is the period of the failing batches)
list(TRANSFORM used REPLACE "^index_fault = " "")
list(REMOVE_DUPLICATES used)
foreach(fault IN LISTS used)
  if(NOT fault IN_LIST faults)
    message(SEND_ERROR "A test asks for the fault ${fault}, which the code does not have.")
  endif()
endforeach()
string(REGEX MATCHALL "taken\\(\"[A-Za-z]+\"" limits "${code}")
list(TRANSFORM limits REPLACE "^taken\\(\"(.*)\"$" "\\1")
list(REMOVE_DUPLICATES limits)
foreach(limit IN LISTS limits)
  if(NOT tests_text MATCHES "${limit}=")
    message(SEND_ERROR "The limit ${limit} (GPUTestHooks_::metal_limits) is not used by a test.")
  endif()
endforeach()
