"""Check the withdrawal, truncated shard, and alternate mount layouts using small fixtures."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from competition.kaggle_inputs import check_inputs, link_segments, resolve_segments


class KaggleInputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.groups = {}
        self.bytes = b"GGUF\x03\x00\x00\x00test"
        for key in ("flash", "glm53_a", "glm53_b"):
            self.groups[key] = {"dataset": "mirror/" + key, "original": "author/" + key + "-original",
                                "version": 1, "files": [{"name": key + ".gguf", "bytes": len(self.bytes)}]}
            base = self.root / "datasets" / "mirror" / key
            base.mkdir(parents=True)
            (base / (key + ".gguf")).write_bytes(self.bytes)
        self.flash = self.root / "datasets/mirror/flash/flash.gguf"

    def test_withdrawal_and_truncated_files(self):
        self.flash.unlink()
        (self.flash.parent / "README.md").write_text("Files withdrawn")
        with self.assertRaisesRegex(FileNotFoundError, "mirror/flash/versions/1: flash.gguf"):
            resolve_segments(self.root, self.groups)
        self.flash.write_bytes(b"GGUF")
        with self.assertRaisesRegex(FileNotFoundError, "has 4 bytes, expected 12"):
            resolve_segments(self.root, self.groups)
        self.flash.write_bytes(b"X" * len(self.bytes))
        with self.assertRaisesRegex(FileNotFoundError, "invalid GGUF"):
            resolve_segments(self.root, self.groups)

    @unittest.skipUnless(os.name == "posix", "Scorer symlinks use the Linux filesystem")
    def test_alternate_mount_and_fresh_scorer_links(self):
        fallback = self.root / "other-mirror/version-1" / self.flash.name
        fallback.parent.mkdir(parents=True)
        self.flash.rename(fallback)
        self.flash.write_bytes(b"bad")
        files = resolve_segments(self.root, self.groups)
        self.assertEqual(files[self.flash.name], fallback)
        temp = self.root / "temp"
        first, combined = link_segments(files, self.groups, temp)
        first_file = first / self.flash.name
        first_file.unlink()
        first_file.symlink_to(self.flash)
        second, _ = link_segments(files, self.groups, temp)
        self.assertNotEqual(first, second)
        self.assertEqual((second / self.flash.name).resolve(), fallback)
        self.assertEqual(len(list(combined.iterdir())), 2)

    def test_other_inputs_and_pb115_schema(self):
        sources = {"dataset_sources": [g["dataset"] for g in self.groups.values()] + ["lumibee/ntl-prefixb-full-115"],
                   "kernel_sources": ["author/reader"], "model_sources": ["author/qwen/Transformers/base/1"],
                   "competition_sources": ["name-that-llm"]}
        pb = self.root / "ntl-prefixb-full-115"
        pb.mkdir()
        (self.root / "reader").mkdir()
        (self.root / "models/author/qwen/transformers/base/1").mkdir(parents=True)
        data = self.root / "competitions/name-that-llm"
        data.mkdir(parents=True)
        (data / "train.csv").touch()
        with self.assertRaisesRegex(FileNotFoundError, "name-that-llm"):
            check_inputs(self.root, sources, self.groups)
        (data / "test.csv").touch()
        for name in ("flash_features.csv", "glm53_features.csv", "paired_token_features.parquet"):
            (pb / name).touch()
        (pb / "spec.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "PB115"):
            check_inputs(self.root, sources, self.groups)
        (pb / "spec.json").write_text(json.dumps({"format": "ntl-prefixb-115-v1", "features_54": [0]*54,
                                                  "features_61": [0]*61}))
        self.assertEqual(check_inputs(self.root, sources, self.groups)[0], pb)
