"""Exercise the approval boundary using a throwaway store and synthetic spectra."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import baseline as b


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        store = patch.object(b, "STORE", self.root)
        store.start()
        self.addCleanup(store.stop)
        self.old, self.new = self.root / "v1", self.root / "v2"
        self.pointer = self.root / "CURRENT"
        self.pointer.write_text("v1\n")
        for folder, value in [(self.old, 100.), (self.new, 101.)]:
            folder.mkdir()
            np.savez(folder / "P01.npz", P0=np.array([0., value]))
            manifest = dict(inputs={}, source={}, commit="test", cases={"P01": {}},
                            checksums={"P01": b.digest(folder / "P01.npz")})
            if folder == self.new:
                manifest["parent"] = dict(version="v1", sha256=stamp)
            (folder / "manifest.json").write_text(json.dumps(manifest))
            stamp = b.digest(folder / "manifest.json")
            if folder == self.old:
                (self.root / "CHANGELOG.md").write_text(f"## v1\n\nManifest SHA-256 `{stamp}`\n")
        self.phrase = "PROMOTE v1 TO v2 " + stamp[:12]
        self.report = self.root / "report.json"
        self.data = dict(mode="validate", reference=str(self.new), reference_sha256=stamp,
                         metadata=manifest, failures=[],
                         measurements={"P01": dict(errors=[], max_scaled_diff=0.)})
        self.report.write_text(json.dumps(self.data))

    def simulate(self, answer, tty=True):
        with contextlib.redirect_stdout(io.StringIO()), patch.object(b.sys.stdin, "isatty", return_value=tty), \
                patch.object(b.sys.stdout, "isatty", return_value=tty), patch("builtins.input", side_effect=answer):
            b.promote(self.new, self.report, "synthetic", "test only")

    def test_review_and_manual_switch(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            b.review(self.new)
        self.assertIn("1.00000%", out.getvalue())
        self.assertEqual(b.current(), self.old)
        self.simulate(lambda _: self.phrase)
        self.assertEqual(b.current(), self.new)
        self.assertTrue(self.old.exists())
        with self.assertRaises(ValueError):
            b.review(self.new)

    def test_no_confirmation(self):
        for answer, tty in [("yes", True), (self.phrase, False), ("", True)]:
            with self.assertRaises(ValueError):
                self.simulate(lambda _: answer, tty)
            self.assertEqual(b.current(), self.old)

    def test_invalid_reports(self):
        for change in [dict(mode="record"), dict(mode="b112"), dict(failures=["P01"]),
                       dict(reference_sha256="wrong"), dict(measurements={})]:
            self.report.write_text(json.dumps({**self.data, **change}))
            with self.assertRaises(ValueError):
                self.simulate(lambda _: self.phrase)
            self.assertEqual(b.current(), self.old)

    def test_changed_during_confirmation(self):
        def change(_):
            (self.new / "P01.npz").write_bytes(b"changed")
            return self.phrase
        with self.assertRaises(ValueError):
            self.simulate(change)
        self.assertEqual(b.current(), self.old)

    def test_overwrite_and_pointer(self):
        with self.assertRaises(FileExistsError):
            b.record_target(Path("v1"))
        with self.assertRaises(ValueError):
            b.version_path("../v2")
        self.pointer.write_text("v2")
        with self.assertRaises(ValueError):
            b.current()


if __name__ == "__main__":
    unittest.main()
