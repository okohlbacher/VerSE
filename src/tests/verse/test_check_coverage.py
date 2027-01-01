# Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
# SPDX-License-Identifier: BSD-3-Clause
import pathlib
import tempfile
import unittest

import check_coverage as coverage


class TestCoverage(unittest.TestCase):
    def test_shared_inline_definition(self):
        path = coverage.ROOT + "src/openms/source/ANALYSIS/ID/VERSE/VerSEImpl.h"
        header = f"SF:{path}\nFN:7,shared\n"
        a = header + "FNDA:0,shared\nFN:8,missing\nFNDA:0,missing\nLF:2\nLH:0\nend_of_record\n"
        b = header + "FNDA:33,shared\nLF:1\nLH:1\nend_of_record\n"
        extra = "SF:/unrelated.cpp\nFN:1,unrelated\nLF:100\nend_of_record\n"
        reports = [('z', a), ('b', b), ('a', b), ('other', extra)]
        for inputs in (reports, reversed(reports)):
            order, functions = coverage.object_maps(inputs)
            self.assertEqual(order, ['z', 'a', 'b', 'other'])
            self.assertEqual(functions, {(path, 'shared'): [7, 33], (path, 'missing'): [8, 0]})
            with tempfile.TemporaryDirectory() as d:
                lcov = pathlib.Path(d) / 'coverage.lcov'
                lcov.write_text(header + 'FNDA:0,shared\nLF:4\nLH:3\nBRF:2\nBRH:1\nend_of_record\n')
                percent, missed = coverage.read(lcov, functions)
                relative = path.removeprefix(coverage.ROOT)
                self.assertEqual(percent[relative], (75.0, 50.0))
                self.assertEqual(missed, {(relative, 'missing'): 1})


if __name__ == "__main__":
    unittest.main()
