"""Verify a downloaded Kaggle version and its outputs against the release and the visible test IDs."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cells(nb):
    return [(c["cell_type"], "".join(c["source"]).replace("\r\n", "\n")) for c in nb["cells"]]


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, default=here / "release")
    p.add_argument("--official", required=True, type=Path)
    p.add_argument("--pulled", required=True, type=Path, help="kaggle kernels pull REF/VERSION -m output")
    p.add_argument("--output", required=True, type=Path, help="kaggle kernels output REF/VERSION directory")
    p.add_argument("--version", required=True, type=int)
    args = p.parse_args()
    cloud = read_json(args.pulled / "kernel-metadata.json")
    template = read_json(args.release / "kernel-metadata.template.json")
    local_path = args.release / template["code_file"]
    local, uploaded = read_json(local_path), read_json(args.pulled / cloud["code_file"])
    assert cells(local) == cells(uploaded)
    assert local["metadata"]["kaggle"]["dataSources"] == uploaded["metadata"]["kaggle"]["dataSources"]
    for key in ("dataset_sources", "kernel_sources", "model_sources", "competition_sources"):
        assert sorted(template[key]) == sorted(cloud[key])
    for key in ("enable_internet", "is_private", "machine_shape", "docker_image", "enable_gpu"):
        assert template[key] == cloud[key], key
    groups = read_json(here / "glm-segments.json")
    sizes = {f["name"]: f["bytes"] for g in groups.values() for f in g["files"]}
    mounts = read_json(args.output / "input-check.json")
    assert mounts["sources"] == len(uploaded["metadata"]["kaggle"]["dataSources"]) == 47
    assert {n: f["bytes"] for n, f in mounts["glm_files"].items()} == sizes
    parquet = args.output / "submission.parquet"
    frame = pd.read_parquet(parquet)
    with zipfile.ZipFile(args.official) as archive:
        with archive.open("test.csv") as f:
            ids = [r["id"] for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))]
        with archive.open("train.csv") as f:
            labels = {r["model"] for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))}
    audit, probe = (read_json(args.output / name) for name in ("variant-proof.json", "fingerprint-run.json"))
    assert frame.columns.tolist() == ["id", "model"] and frame.id.is_unique
    assert frame.id.astype(str).tolist() == ids and frame.model.isin(labels).all()
    assert audit["rows"] == probe["rows"] == len(frame) and audit["sha256"] == sha(parquet)
    assert probe["visible_preview"] and audit["visible_preview"] and probe["gpu_rows"] == len(frame)
    receipt = dict(notebook=cloud["id"], version=args.version, notebook_sha256=sha(local_path),
                   input_report_sha256=sha(args.output / "input-check.json"), sources=mounts["sources"],
                   glm_shards=len(sizes), glm_bytes=sum(sizes.values()), visible_rows=len(frame),
                   gpu_rows=probe["gpu_rows"], submission_sha256=audit["sha256"], machine_shape=cloud["machine_shape"],
                   docker_image=cloud["docker_image"], internet_enabled=cloud["enable_internet"])
    (args.release / "kaggle-preview.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
