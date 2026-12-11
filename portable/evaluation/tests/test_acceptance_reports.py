"""Keep original review outcomes separate from binary task failures."""
import importlib.util
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('native_episode_comparison',HERE/'acceptance/compare_closed_loop.py')
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)


class OriginalOutcomeReportTests(unittest.TestCase):
    def test_review_and_invalid_outcomes_do_not_become_binary_failures(self):
        self.assertIs(report.primary_success('SUCCESS'),True)
        self.assertIs(report.primary_success('FAILURE'),False)
        for status in ['REVIEW','INVALID','RUNNING',None]:
            self.assertIsNone(report.primary_success(status))


if __name__=='__main__':unittest.main()
