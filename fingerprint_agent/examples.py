"""Attach a few unlabelled public inputs to an already frozen release."""
import csv
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path

from .data import read_passages, text_key


def attach_public_examples(source: Path, directory: Path):
    if source.suffix.lower() != ".zip":
        return
    with zipfile.ZipFile(source) as archive:
        names = [n for n in archive.namelist() if n.split("/")[-1] == "test.csv"]
        if len(names) != 1:
            return
        known = {text_key(r.text) for r in read_passages(source)}
        examples = []
        with archive.open(names[0]) as file:
            reader = csv.DictReader(io.TextIOWrapper(file, encoding="utf-8-sig", newline=""))
            for row in reader:
                text = (row.get("text") or "").strip()
                digest = text_key(text)
                if row.get("id") and text and digest not in known:
                    examples.append({"id": row["id"], "text": text, "kind": "public"})
                    known.add(digest)
                if len(examples) == 3:
                    break
    if examples:
        with tempfile.NamedTemporaryFile("w", dir=directory, suffix=".tmp", delete=False, encoding="utf-8") as f:
            json.dump(examples, f, ensure_ascii=False)
        os.replace(f.name, directory / "public-examples.json")
