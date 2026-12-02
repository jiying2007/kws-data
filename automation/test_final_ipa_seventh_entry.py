"""Public CLI wiring and input-boundary tests for the seventh private G1 verifier."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENTRY = HERE / "english_voxcpm_v7_evaluate.py"


class SeventhEntryTests(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, "-IB", str(ENTRY), *args], capture_output=True, text=True
        )

    def test_both_registered_methods_are_addressable(self):
        for command in ("composite-ipa", "composite-ipa-v7"):
            with self.subTest(command=command):
                result = self.invoke(command, "--help")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--bundle", result.stdout)
        self.assertIn("--calibration-lock-sha", self.invoke("composite-ipa-v7", "--help").stdout)

    def test_unrecognized_private_archive_cannot_open_a_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "invalid.zip"
            archive.write_bytes(b"invalid")
            result = self.invoke("composite-ipa-v7", "--bundle", str(archive), "--verify-bundle")
            self.assertEqual(result.returncode, 2)
            self.assertIn("SEVENTH_ARCHIVE_LENGTH", result.stderr)
            self.assertEqual(list(Path(directory).iterdir()), [archive])


if __name__ == "__main__":
    unittest.main()
