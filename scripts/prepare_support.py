"""Recreate the pinned, training-only supplement used by the demo."""
import argparse
import csv
import gzip
import hashlib
import io
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path


SOURCES = (
    ("harvest", "willrice/name-that-llm-openrouter-harvest", 5,
     "f7fd25a04fb54a0a365906089047283286c6d9a7b7ebdc954dc826b4083f622a", "passages.csv"),
    ("claude", "seyitkaangunes/ntl-extra-api-passages", 2,
     "6fd3ae76c806cdf0f53f10e94e15993e2232564bac4a0f63e13f530309d1df6a", "ntl_extra_passages_claude.csv"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harvest", type=Path, help="Use an already downloaded Harvest ZIP.")
    parser.add_argument("--claude", type=Path, help="Use an already downloaded Extra API Passages ZIP.")
    parser.add_argument("--out", type=Path, default=Path("data/support.csv.gz"))
    args = parser.parse_args()
    by_model = defaultdict(list)
    for source, slug, version, sha, filename in SOURCES:
        path = getattr(args, source)
        if path:
            binary = path.read_bytes()
        else:
            url = f"https://www.kaggle.com/api/v1/datasets/download/{slug}?datasetVersionNumber={version}"
            with urllib.request.urlopen(url, timeout=90) as response:
                binary = response.read()
        if hashlib.sha256(binary).hexdigest() != sha:
            raise ValueError(f"{source}: archive checksum differs from the pinned version.")
        with zipfile.ZipFile(io.BytesIO(binary)) as archive, archive.open(filename) as file:
            for row in csv.DictReader(io.TextIOWrapper(file, encoding="utf-8-sig")):
                label = row.get("model") or row["label"]
                if source == "harvest" and row["served_model"].split("/")[-1] != label:
                    continue
                by_model[label].append([source + "-" + row["id"], "extra-" + row["prompt_id"],
                                        row["text"].strip(), label])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["id", "prompt_id", "text", "model"])
            for label, rows in sorted(by_model.items()):
                rows.sort(key=lambda r: hashlib.sha256(r[0].encode()).digest())
                selected = rows[:250]
                writer.writerows(selected)
                print(f"{label:24} {len(selected):4}")


if __name__ == "__main__":
    main()
