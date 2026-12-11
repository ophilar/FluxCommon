import hashlib
import io
import tempfile
import unittest
from pathlib import Path

from fluxcommon_ml_experiments.artifacts import file_sha256, publish_no_replace, stream_sha256
from fluxcommon_ml_experiments.calibration import select_recall_cutoff
from fluxcommon_ml_experiments.records import read_csv_records


class ReusablePrimitivesTest(unittest.TestCase):
    def test_stream_and_file_identity(self):
        data = bytes(range(256)) * 5000
        expected = hashlib.sha256(data).hexdigest()
        self.assertEqual(stream_sha256(io.BytesIO(data), chunk_size=113), expected)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture"
            path.write_bytes(data)
            self.assertEqual(file_sha256(path), expected)
        with self.assertRaises(ValueError):
            stream_sha256(io.BytesIO(data), chunk_size=0)

    def test_publication_does_not_replace(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "staged"
            destination = Path(directory) / "published"
            source.write_bytes(b"first")
            publish_no_replace(source, destination)
            self.assertEqual(destination.read_bytes(), b"first")
            self.assertTrue(source.exists())
            source.unlink()
            source.write_bytes(b"second")
            with self.assertRaises(FileExistsError):
                publish_no_replace(source, destination)
            self.assertEqual(destination.read_bytes(), b"first")
            self.assertEqual(source.read_bytes(), b"second")

    def test_csv_structure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.csv"
            path.write_bytes('\ufeffid,description\r\n1,"hello,\nworld"\r\n'.encode())
            self.assertEqual(list(read_csv_records(path, required=("id",))),
                             [{"id": "1", "description": "hello,\nworld"}])
            for data in ('a,a\n1,2\n', 'a,b\n1\n', 'a,b\n1,2,3\n', 'a,b\n"unterminated'):
                path.write_text(data, encoding="utf-8")
                with self.assertRaises(ValueError):
                    list(read_csv_records(path))
            path.write_text('a,b\n\n1,2\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                list(read_csv_records(path))
            self.assertEqual(list(read_csv_records(path, skip_blank=True)), [{"a": "1", "b": "2"}])
            with self.assertRaises(ValueError):
                list(read_csv_records(path, required=("missing",)))

    def test_calibration_selects_precision_and_breaks_ties(self):
        self.assertEqual(select_recall_cutoff([.1, .4, .6, .9], [10, 8, 6, 1], [10, 4, 3, 0], [0, 2, 4, 9], minimum_recall=.6), .6)
        self.assertEqual(select_recall_cutoff([.1, .4, .6, .9], [10, 8, 6, 1], [10, 4, 3, 0], [0, 2, 4, 9], minimum_recall=.8), .4)

    def test_calibration_rejects_inconsistent_or_infeasible_counts(self):
        for args in (([.1, .5], [1, 1], [0, 0], [1, 0]), ([.1], [1, 1], [0], [0]), ([.1], [0], [0], [2])):
            with self.assertRaises(ValueError):
                select_recall_cutoff(*args, minimum_recall=.75)
        with self.assertRaises(ValueError):
            select_recall_cutoff([.1], [1], [0], [0], minimum_recall=float("nan"))


if __name__ == "__main__":
    unittest.main()
