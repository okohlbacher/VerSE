// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Chris Bielow $
// $Authors: Marc Sturm, Chris Bielow $
// --------------------------------------------------------------------------

#include <OpenMS/CONCEPT/ClassTest.h>
#include <OpenMS/test_config.h>

///////////////////////////

#include <OpenMS/FORMAT/TextFile.h>
#include <iostream>
#include <vector>

#ifndef _WIN32
#include <csignal>
#include <sys/resource.h>
#endif

using namespace OpenMS;
using namespace std;

///////////////////////////

START_TEST(String, "$Id$")

/////////////////////////////////////////////////////////////

TextFile* ptr = nullptr;
TextFile* nullPointer = nullptr;

START_SECTION((TextFile()))
  ptr = new TextFile();
  TEST_NOT_EQUAL(ptr, nullPointer)
END_SECTION

START_SECTION((TextFile(const std::string& filename, bool trim_lines = false, Int first_n = -1, bool skip_empty_lines = false) ))
  // just some basic stuff, since the C'Tor calls load() directly
  TextFile file(OPENMS_GET_TEST_DATA_PATH("TextFile_test_infile.txt"));
  TextFile::ConstIterator file_it = file.begin();
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "first_line", true)
  file_it += 3;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "middle_line", true)
  file_it += 7;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "last_line", true)
  TEST_EQUAL((file.end() - file.begin()), 11)

  TextFile file2(OPENMS_GET_TEST_DATA_PATH("TextFile_test_empty_infile.txt"));
  TEST_EQUAL((file2.end() - file2.begin()), 0)
END_SECTION

START_SECTION((~TextFile()))
  delete ptr;
END_SECTION


START_SECTION((void load(const std::string& filename, bool trim_lines = false, Int first_n = -1, bool skip_empty_lines = false) ))
  TextFile file;

  TEST_EXCEPTION(Exception::FileNotFound, file.load("FileDoesNotExist.txt"))

  file.load(OPENMS_GET_TEST_DATA_PATH("TextFile_test_infile.txt"));
  TEST_EQUAL((file.end() - file.begin()), 11)
  TextFile::ConstIterator file_it = file.begin();
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "first_line", true)
  file_it += 3;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "middle_line", true)
  file_it += 7;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "last_line", true)

  //trimmed
  file.load(OPENMS_GET_TEST_DATA_PATH("TextFile_test_infile.txt"),true);
  TEST_EQUAL((file.end() - file.begin()), 11)
  file_it = file.begin();
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "first_line", true)
  file_it += 3;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "middle_line", true)
  file_it += 2;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "space_line", true)
  ++file_it;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "tab_line", true)
  ++file_it;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "back_space_line", true)
  ++file_it;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "back_tab_line", true)
  file_it += 2;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "last_line", true)

  //only first few
  file.load(OPENMS_GET_TEST_DATA_PATH("TextFile_test_infile.txt"),true,1);
  TEST_EQUAL((file.end() - file.begin()), 1)
  file_it = file.begin();
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "first_line", true)

  file.load(OPENMS_GET_TEST_DATA_PATH("TextFile_test_infile.txt"),true,3);
  TEST_EQUAL((file.end() - file.begin()), 3)
  file_it = file.begin();
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "first_line", true)
  ++file_it;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)).empty(), true)
  ++file_it;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)).empty(), true)

  file.load(OPENMS_GET_TEST_DATA_PATH("TextFile_test_infile.txt"),true,4);
  TEST_EQUAL((file.end() - file.begin()), 4)
  file_it = file.begin();
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "first_line", true)
  ++file_it;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)).empty(), true)
  ++file_it;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)).empty(), true)
  ++file_it;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "middle_line", true)

  file.load(OPENMS_GET_TEST_DATA_PATH("TextFile_test_infile.txt"),true, -1, true);
  TEST_EQUAL((file.end() - file.begin()), 7)
  file_it = file.begin();
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "first_line", true)
  ++file_it;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "middle_line", true)
  ++file_it;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "space_line", true)
  file_it += 4;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "last_line", true)

  file.load(OPENMS_GET_TEST_DATA_PATH("TextFile_test_infile.txt"),true, 4, true);
  TEST_EQUAL((file.end() - file.begin()), 4)
  file_it = file.begin();
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "first_line", true)
  ++file_it;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "middle_line", true)
  ++file_it;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "space_line", true)
  ++file_it;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "tab_line", true)
END_SECTION

START_SECTION((void store(const std::string& filename) ))
  TextFile file;

  TEST_EXCEPTION(Exception::UnableToCreateFile, file.store("/does/not/exist/FileDoesNotExist.txt"))

  file.addLine("line1");
  file.addLine("line2\n");
  file.addLine("line3\r\n");
  std::string filename;
  NEW_TMP_FILE(filename);
  file.store(filename);
  file.load(filename);

  // validate loaded content
  TextFile::ConstIterator file_it = file.begin();
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "line1",true);
  ++file_it;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "line2",true);
  ++file_it;
  TEST_EQUAL(StringUtils::trimmed(std::string(*file_it)) == "line3",true);

#ifndef _WIN32
  // a file that cannot be written completely: a limit of the file size makes the writes fail like a full disk does
  // (the 100 bytes are written by the close only)
  rlimit old_limit;
  ABORT_IF(getrlimit(RLIMIT_FSIZE, &old_limit) != 0)
  rlimit limit = old_limit;
  limit.rlim_cur = 64;
  const auto old_handler = std::signal(SIGXFSZ, SIG_IGN);
  for (const Size size : {100, 200000})
  {
    TextFile text;
    text.addLine(std::string(size, 'x'));
    std::string cut;
    NEW_TMP_FILE(cut)
    bool reported = false;
    setrlimit(RLIMIT_FSIZE, &limit);
    try { text.store(cut); }
    catch (const Exception::UnableToCreateFile&) { reported = true; }
    setrlimit(RLIMIT_FSIZE, &old_limit);
    STATUS(size << " bytes")
    TEST_TRUE(reported)
  }
  std::signal(SIGXFSZ, old_handler);
#endif
END_SECTION


/////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////
END_TEST
