"""Regression checks for the F1 trace and correction rules in the R reference."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "bin" / "f2trace_haplotype.py"
SPEC = importlib.util.spec_from_file_location("f2trace_haplotype", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class F2TraceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tracer = MODULE.HaplotypeTracer("test.haps", "test.sample", directory.name)

    def test_first_mismatch_and_tied_tail(self):
        x = np.array([0, 0, 1, 0, 0, 0, 0, 1])
        y = np.array([0, 0, 0, 0, 1, 0, 0, 0])
        z = np.array([0, 0, 1, 1, 0, 0, 1, 0])
        actual = self.tracer.step_hap(x, y, z, 5, 6)
        np.testing.assert_array_equal(actual, [6, 6, 6, 5, 6, 6, 5, 5])

        # A tie uses y for the current SNP, but does not set the previous source.
        actual = self.tracer.step_hap(np.array([1, 0]), np.zeros(2), np.zeros(2), 5, 6)
        np.testing.assert_array_equal(actual, [5, 0])

    def test_rare_source_and_short_terminal_fragments_are_flipped(self):
        for hap in ([5] * 51 + [6] * 3 + [5] * 51, [6] * 50 + [5] * 51 + [6] * 50):
            refs = np.zeros(len(hap), dtype=int)
            actual = self.tracer.correcting_haplotype(np.array(hap), 11, refs, refs)
            np.testing.assert_array_equal(actual, [5] * len(hap))

    def test_low_information_fragment_is_flipped_at_ten_markers(self):
        hap = np.array([5] * 51 + [6] * 52)
        parent1 = np.zeros(len(hap), dtype=int)
        parent2 = np.array([1] * 10 + [0] * 41 + [1] * 11 + [0] * 41)
        actual = self.tracer.correcting_haplotype(hap, 11, parent1, parent2)
        np.testing.assert_array_equal(actual, [6] * len(hap))

    def test_short_fragment_cycle_fails_explicitly(self):
        hap = np.array([5] * 25 + [6] * 25)
        refs = np.zeros(len(hap), dtype=int)
        with self.assertRaises(RuntimeError):
            self.tracer.correcting_haplotype(hap, 11, refs, refs)


if __name__ == "__main__":
    unittest.main()
