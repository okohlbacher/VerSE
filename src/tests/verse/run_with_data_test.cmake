# Checks run_with_data.cmake: a test whose data are missing or changed is not run, and one that fails is no test that was not run
#   cmake -DTEST_DIR=<scratch folder> -P run_with_data_test.cmake
file(REMOVE_RECURSE "${TEST_DIR}")
file(WRITE "${TEST_DIR}/data/a.txt" "a")
file(WRITE "${TEST_DIR}/data/b.txt" "changed")
string(SHA256 a "a")
string(SHA256 b "b")
file(WRITE "${TEST_DIR}/manifest" "${a}  a.txt\n${b}  b.txt\n${b}  c.txt\n")

function(check name files command expected_code expected_text)
  execute_process(COMMAND ${CMAKE_COMMAND} "-DDATA=${TEST_DIR}/data" "-DMANIFEST=${TEST_DIR}/manifest" "-DFILES=${files}" "-DCOMMAND=${command}"
    -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/run_with_data.cmake" RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE out)
  if(NOT code EQUAL expected_code OR NOT out MATCHES "${expected_text}" OR (expected_text STREQUAL "it ran" AND out MATCHES "NOT RUN: "))
    message(SEND_ERROR "${name}: exit code ${code}, not ${expected_code}, or no '${expected_text}' in: ${out}")
  endif()
endfunction()

set(runs "${CMAKE_COMMAND};-E;echo;it ran")
check("data as listed" "a.txt" "${runs}" 0 "it ran")
check("a changed file" "a.txt;b.txt" "${runs}" 0 "NOT RUN: 'b.txt'")
check("a missing file" "c.txt" "${runs}" 0 "NOT RUN: 'c.txt'")
check("a file that is not listed" "d.txt" "${runs}" 1 "is not listed")
check("a test that fails" "a.txt" "${CMAKE_COMMAND};-E;false" 1 "The test failed")
