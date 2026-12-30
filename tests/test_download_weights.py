"""Exercise download paths using local fake file contents and no network."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZipFile

from tools import download_weights as weights


class Downloads(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.hub = Mock()
        self.fetch = self.hub.hf_hub_download
        self.fetch.side_effect = self.local_file
        models = {key: (repo, rev, hashlib.sha256(b"model").hexdigest(), files)
                  for key, (repo, rev, _, files) in weights.MODELS.items()}
        for context in (patch.dict(os.environ, HARNESS_MODEL_ROOT=str(self.root)),
                        patch.dict(sys.modules, huggingface_hub=self.hub),
                        patch.object(weights, "MODELS", models),
                        patch.object(weights, "SAM3_FILES", {k: hashlib.sha256(b"model").hexdigest()
                                                             for k in weights.SAM3_FILES}),
                        patch("builtins.print")):
            context.start()
            self.addCleanup(context.stop)

    def local_file(self, **kw):
        file = kw["local_dir"] / kw["filename"]
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"model")
        return str(file)

    def test_same_revision_and_missing_metadata(self):
        self.assertEqual(weights.main([]), 0)
        self.assertEqual(self.fetch.call_count, 9)
        self.fetch.reset_mock()
        self.assertEqual(weights.main(["--model", "both"]), 0)
        self.fetch.assert_not_called()
        (self.root / "sam3" / "config.json").unlink()
        self.assertEqual(weights.main(["--model", "sam3"]), 0)
        self.fetch.assert_called_once()
        args = self.fetch.call_args.kwargs
        self.assertEqual(args["filename"], "config.json")
        self.assertEqual(args["repo_id"], "facebook/sam3")
        self.assertEqual(args["revision"], "3c879f39826c281e95690f02c7821c4de09afae7")

    def test_bad_download_does_not_replace_existing_file(self):
        target = self.root / "lingbot-depth" / "model.pt"
        target.parent.mkdir()
        target.write_bytes(b"old")

        def invalid(**kw):
            path = Path(self.local_file(**kw))
            path.write_bytes(b"bad")
            return path

        self.fetch.side_effect = invalid
        self.assertEqual(weights.main(["--model", "lingbot-depth"]), 1)
        self.assertEqual(target.read_bytes(), b"old")
        self.fetch.side_effect = self.local_file
        self.assertEqual(weights.main(["--model", "lingbot-depth"]), 0)
        self.assertTrue(self.fetch.call_args.kwargs["force_download"])
        self.assertEqual(target.read_bytes(), b"model")

    def test_one_model_failure_does_not_skip_the_other(self):
        def partial(**kw):
            if kw["filename"] == "model.pt":
                raise OSError()
            return self.local_file(**kw)

        self.fetch.side_effect = partial
        self.assertEqual(weights.main(["--model", "both"]), 1)
        self.assertTrue((self.root / "sam3" / "model.safetensors").is_file())

    def test_check_and_browser_import_do_not_use_the_network(self):
        source = self.root / "downloads"
        source.mkdir()
        (source / "model.pt").write_bytes(b"model")
        self.assertEqual(weights.main(["--check"]), 1)
        self.assertFalse((self.root / "sam3").exists())
        self.assertEqual(weights.main(["--model", "lingbot-depth", "--from-dir", str(source)]), 0)
        self.assertEqual(weights.main(["--model", "lingbot-depth", "--check"]), 0)
        sam = source / "sam3"
        sam.mkdir()
        for file in weights.MODELS["sam3"][3]:
            (sam / file).write_bytes(b'{"valid":1}' if file.endswith(".json") else b"model")
        for name in weights.SAM3_FILES:
            weights.SAM3_FILES[name] = weights.sha256(sam / name)
        (sam / "config.json").write_bytes(b"<html>sign in</html>")
        self.assertEqual(weights.main(["--from-dir", str(source)]), 1)
        self.assertFalse((self.root / "sam3/config.json").exists())
        (sam / "config.json").write_bytes(b'{"valid":1}')
        self.assertEqual(weights.main(["--from-dir", str(source)]), 0)
        self.assertEqual(weights.main(["--check"]), 0)
        (self.root / "sam3/config.json").write_bytes(b'{"valid":2}')
        self.assertEqual(weights.main(["--check"]), 1)
        self.assertEqual(weights.main(["--from-dir", str(source)]), 0)
        self.assertEqual(weights.main(["--check"]), 0)
        (self.root / "sam3/model.safetensors").write_bytes(b"corrupt")
        self.assertEqual(weights.main(["--check"]), 1)
        self.hub.hf_hub_download.assert_not_called()

    def test_browser_download_must_pass_digest_before_it_replaces_the_destination(self):
        dest = self.root / "lingbot-depth/model.pt"
        dest.parent.mkdir()
        dest.write_bytes(b"old")
        source = self.root / "downloads"
        source.mkdir()
        (source / "model.pt").write_bytes(b"incomplete")
        self.assertEqual(weights.main(["--model", "lingbot-depth", "--from-dir", str(source)]), 1)
        self.assertEqual(dest.read_bytes(), b"old")
        self.fetch.assert_not_called()

    def test_mdm_installs_only_pinned_files_and_preserves_existing_source(self):
        archive = self.root / "source.zip"
        vendor = self.root / ".vendor"
        prefix = f"lingbot-depth-{weights.MDM_REVISION}/"
        with ZipFile(archive, "w") as z:
            z.writestr(prefix+"mdm/../../escape", b"invalid")
        with self.assertRaises(ValueError):
            weights.install_mdm(archive, vendor)
        self.assertFalse((vendor / "lingbot-depth").exists())
        with ZipFile(archive, "w") as z:
            for name in ("LICENSE", "mdm/model/v2.py", "examples/0/rgb.png", "extra.txt"):
                z.writestr(prefix+name, b"sample")
        weights.install_mdm(archive, vendor)
        self.assertTrue((vendor / "lingbot-depth/mdm/model/v2.py").is_file())
        self.assertTrue((vendor / "lingbot-depth/examples/0/rgb.png").is_file())
        self.assertFalse((vendor / "lingbot-depth/extra.txt").exists())
        with self.assertRaises(FileExistsError):
            weights.install_mdm(archive, vendor)
