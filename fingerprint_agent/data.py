"""Read labelled passages and partition whole prompts before fitting any tool."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import random
import unicodedata
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    id: str
    prompt_id: str
    text: str
    model: str


def text_key(text: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def read_passages(path: Path) -> list[Passage]:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            matches = [p for p in archive.namelist() if p.split("/")[-1] == "train.csv"]
            if len(matches) != 1:
                raise ValueError("The archive must contain exactly one train.csv.")
            with archive.open(matches[0]) as binary:
                return parse_rows(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as source:
        return parse_rows(source)


def parse_rows(source) -> list[Passage]:
    reader = csv.DictReader(source)
    fields = ("id", "prompt_id", "text", "model")
    if not set(fields).issubset(reader.fieldnames or []):
        raise ValueError("Labelled input requires id, prompt_id, text and model columns.")
    rows = []
    ids, texts = set(), set()
    for line, row in enumerate(reader, start=2):
        values = [(row.get(key) or "").strip() for key in fields]
        if not all(values):
            raise ValueError(f"Missing value on row {line}.")
        sample = Passage(*values)
        digest = text_key(sample.text)
        if sample.id in ids or digest in texts:
            raise ValueError(f"Duplicate passage or ID on row {line}. Deduplicate before splitting.")
        ids.add(sample.id)
        texts.add(digest)
        rows.append(sample)
    if not rows:
        raise ValueError("The dataset is empty.")
    return rows


def split_prompts(rows: list[Passage], seed: int) -> dict[str, list[Passage]]:
    groups = sorted({r.prompt_id for r in rows})
    if len(groups) < 5:
        raise ValueError("At least five distinct prompts are required.")
    random.Random(seed).shuffle(groups)
    n_eval = max(1, round(0.15 * len(groups)))
    membership = dict.fromkeys(groups, "train")
    membership.update(dict.fromkeys(groups[:n_eval], "development"))
    membership.update(dict.fromkeys(groups[n_eval:2*n_eval], "heldout"))
    splits = {k: [] for k in ("train", "development", "heldout")}
    for row in sorted(rows, key=lambda r: r.id):
        splits[membership[row.prompt_id]].append(row)
    labels = {r.model for r in rows}
    if len(labels) < 2 or any({r.model for r in part} != labels for part in splits.values()):
        raise ValueError("Each split needs examples from every candidate model. Check label coverage.")
    return splits


def describe_splits(splits: dict[str, list[Passage]]) -> dict:
    return {name: {"passages": len(rows), "prompts": len({r.prompt_id for r in rows}),
                   "by_model": dict(sorted(Counter(r.model for r in rows).items())),
                   "prompt_ids": sorted({r.prompt_id for r in rows})}
            for name, rows in splits.items()}
