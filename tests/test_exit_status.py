import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ExitStatusTests(unittest.TestCase):
    def run_steamroller(self, script_status, *args):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "SConstruct").write_text(
                "import sys\n"
                "Command('result', [], [[sys.executable, 'task.py']])\n",
                encoding="utf-8",
            )
            (project / "task.py").write_text(
                f"raise SystemExit({script_status})\n", encoding="utf-8"
            )
            env = os.environ.copy()
            env["SCONSFLAGS"] = ""
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
            return subprocess.run(
                [sys.executable, "-c", "import steamroller; steamroller.main()", *args],
                cwd=project,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )

    def test_failed_script_fails_build(self):
        for args in ([], ["--keep-going"], ["--keep-going", "-j2"]):
            with self.subTest(args=args):
                result = self.run_steamroller(7, *args)
                self.assertIn("Error 7", result.stderr)
                self.assertEqual(result.returncode, 2, result.stderr)

    def test_successful_script(self):
        for args in ([], ["-j2"]):
            with self.subTest(args=args):
                result = self.run_steamroller(0, *args)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_ignored_failure(self):
        result = self.run_steamroller(7, "--ignore-errors")
        self.assertIn("Error 7", result.stderr)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_question_mode_with_missing_target(self):
        result = self.run_steamroller(0, "--question")
        self.assertEqual(result.returncode, 1, result.stderr)
