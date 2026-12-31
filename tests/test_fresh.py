"""Offline fixtures for the full development evaluation set."""
import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from bench import fresh


class FreshTests(unittest.TestCase):
    def test_only_source_and_issue_reach_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"snapshots"
            folder.mkdir()
            path = folder/"example.tar.gz"
            data = b"def example():\n    return 0\n"
            with tarfile.open(path, "w:gz") as tar:
                info = tarfile.TarInfo("archive/mod.py")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            digest = fresh.sha(path)
            task = dict(instance_id="example", repo="repo", problem_statement="Return one",
                        patch="private-reference", test_patch="private-tests", FAIL_TO_PASS=["private-target"])
            fresh.write(root/"tasks.json",[task])
            fresh.write(root/"controls.json", {"example":dict(status="valid",archive_sha256=digest)})
            fresh.write(root/"snapshots.json", {"example":digest})
            cases, tests, sources = fresh.prepare(root, {"example":("mod.py",2,2)})
            self.assertNotIn("private", str(cases))
            self.assertIn("<EDIT>\n    return 0\n</EDIT>", cases["example"]["prompt"])
            self.assertEqual(tests["example"][1]["test_patch"], "private-tests")
            self.assertNotIn("patch",tests["example"][1])
            self.assertEqual(sources["example"][1:3], (2,2))
            with self.assertRaises(ValueError):
                fresh.prepare(root, {"example":("mod.py",0,3)})
            path.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                fresh.prepare(root, {"example":("mod.py",2,2)})

    def test_excluded_control_never_reaches_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fresh.write(root/"tasks.json",[dict(instance_id="bad")])
            fresh.write(root/"controls.json",{"bad":dict(status="excluded")})
            fresh.write(root/"snapshots.json",{})
            self.assertEqual(fresh.prepare(root, {"bad":("file",1,2)}), ({},{},{}))
            with self.assertRaises(ValueError):
                fresh.write(root/"tasks.json",[])

    def test_public_control_record_matches_frozen_windows(self):
        report = fresh.read(Path(__file__).resolve().parents[1]/"reports/fresh-controls.json")
        self.assertEqual(report["split"], "dev")
        self.assertEqual(report["parquet_sha256"], fresh.SHA)
        self.assertEqual(report["screened"], report["valid"])
        self.assertEqual(set(report["issues"]), set(fresh.WINDOWS))
        for uid, row in report["issues"].items():
            self.assertEqual(row["status"], "valid")
            self.assertEqual(tuple(row["window"]), fresh.WINDOWS[uid])
            self.assertGreater(row["target"], 0)
            self.assertEqual(row["base_failures"] - row["reference_failures"], row["target"])
