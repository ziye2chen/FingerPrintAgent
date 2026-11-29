"""Fetch the pinned public data needed to reproduce the local competition experiments."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import requests


HERE = Path(__file__).resolve().parent
REF = "https://www.kaggle.com/api/v1/kernels/pull/flexonafft/ntl-kiro-reproduction-residual-after-glm"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url, path, verify):
    if path.is_file() and verify(path):
        print("Verified", path.name)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with requests.get(url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with tmp.open("wb") as f:
            for block in response.iter_content(1024 * 1024):
                f.write(block)
    if not verify(tmp):
        raise ValueError(f"Upstream file differs from the pinned release: {path.name}")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--qwen", action="store_true", help="Also fetch the frozen 4B model from Hugging Face")
    args = p.parse_args()
    lock = json.loads((HERE / "assets-lock.json").read_text(encoding="utf-8"))
    def reference_ok(path):
        content = json.loads(path.read_text(encoding="utf-8"))["blob"]["source"]
        return hashlib.sha256(content.encode()).hexdigest() == "a02398c7d6b5ddcf3c0c8946d9b8326b577de175cd685d69d770083aee69c3cd"
    download(REF + "?versionLabel=v62", args.assets / "reference-v62-response.json", reference_ok)
    for filename, sha in lock["public_assets"].items():
        if filename == "ntl_open_pool.parquet":
            slug, version, dst = "crtproduction/name-that-llm-open-pool", 19, args.assets / filename
        elif filename == "pb115.zip":
            slug, version, dst = "lumibee/ntl-prefixb-full-115", 1, args.assets / filename
        else:
            slug, version = "lightningv08/ntl-olmo2-native24-final-inference-assets", 23
            dst = args.assets / "calibration" / filename
        remote = filename.replace("__", "/")
        url = f"https://www.kaggle.com/api/v1/datasets/download/{slug}/{quote(remote, safe='')}?datasetVersionNumber={version}"
        download(url, dst, lambda f: digest(f) == sha)
    if args.qwen:
        from huggingface_hub import snapshot_download
        model = args.assets / "qwen3-4b-base"
        if not all((model / name).is_file() and digest(model / name) == sha
                   for name, sha in lock["qwen_weights_sha256"].items()):
            snapshot_download("Qwen/Qwen3-4B-Base", revision=lock["qwen_revision"], local_dir=model)
        for name, sha in lock["qwen_weights_sha256"].items():
            if digest(model / name) != sha:
                raise ValueError(f"Unexpected Qwen weights: {name}")


if __name__ == "__main__":
    main()
