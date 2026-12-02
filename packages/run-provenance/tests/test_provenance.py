import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fluxcommon_run_provenance import Completion, Invocation

EXECUTABLE = Path(sys.executable).resolve()
with EXECUTABLE.open("rb") as binary:
    DIGEST = hashlib.sha256(binary.read()).hexdigest()


class RunProvenanceTest(unittest.TestCase):
    def test_records_a_real_process_failure_with_argv_and_cwd(self):
        command = (str(EXECUTABLE), "-c", "import sys; print('sample'); sys.exit(7)")
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory).resolve()
            invocation = Invocation(command, cwd, DIGEST, 3, None)
            process = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=3)
            self.assertEqual(process.stdout, "sample\n")
            record = json.loads(json.dumps(invocation.as_record() | Completion(process.returncode, False).as_record()))
            self.assertEqual(record["command"], list(command))
            self.assertEqual(record["cwd"], str(cwd))
            self.assertEqual(record["executable_sha256"], DIGEST)
            self.assertEqual(record["returncode"], 7)
            self.assertFalse(record["timed_out"])
            self.assertIsNone(record["engine_revision"])

    def test_records_a_real_timeout_explicitly(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            subprocess.run([EXECUTABLE, "-c", "import time; time.sleep(2)"], timeout=0.05)
        self.assertEqual(Completion(None, True).as_record(), {"returncode": None, "timed_out": True})

    def test_rejects_incomplete_or_contradictory_records(self):
        cwd = Path.cwd()
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                Invocation((str(EXECUTABLE),), cwd, DIGEST, timeout, None)
        with self.assertRaises(ValueError):
            Invocation((str(EXECUTABLE),), cwd, "not-a-hash", 3, None)
        with self.assertRaises(ValueError):
            Completion(0, True)
