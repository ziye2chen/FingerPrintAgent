"""Exercise the release's preview and final inference cells against frozen labeled predictions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
import types
import zipfile

import nbformat
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", type=Path, required=True)
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--release", required=True, type=Path)
    p.add_argument("--executed-dir", type=Path, help="Working directory of a completed full notebook preview")
    args = p.parse_args()
    bundle = args.release / "FingerprintAgent.ipynb"
    nb = nbformat.read(bundle, as_version=4)
    nbformat.validate(nb)
    ref = json.loads(json.loads((args.assets / "reference-v62-response.json").read_text(encoding="utf-8"))
                     ["blob"]["source"])
    groups = json.loads(Path(__file__).with_name("glm-segments.json").read_text(encoding="utf-8"))
    replacements = {g["replaces_version_id"]: g["version_id"] for g in groups.values()}
    pins = ref["metadata"]["kaggle"]["dataSources"]
    expected = [{**p, "sourceId": replacements.get(p["sourceId"], p["sourceId"])}
                if p["sourceType"] == "datasetVersion" else p for p in pins]
    assert (len(pins) == 47 and sum(a != b for a, b in zip(pins, expected)) == 3
            and nb.metadata.kaggle.dataSources == expected)
    codes = [c.source for c in nb.cells if c.cell_type == "code"]
    for i, src in enumerate(codes):
        src = src.split("\n", 1)[1] if src.startswith("%%writefile") else src
        compile(src, f"cell_{i}", "exec")
    def find(marker):
        hits = [c for c in codes if marker in c]
        if len(hits) != 1:
            raise AssertionError((marker, len(hits)))
        return hits[0]
    module = types.ModuleType("fingerprint_probe")
    exec(find("%%writefile fingerprint_probe.py").split("\n", 1)[1], module.__dict__)
    sys.modules[module.__name__] = module
    preview = find("# Verify a real predictions file")
    run = find("def _fa_model_dir():")
    # Substitute only the local model resolver and the location of the upstream audit log.
    run = run.replace("def _fa_model_dir():", "def _fa_model_dir():\n    return _local_model_dir", 1)
    audit_src = find("# Audit the ID order").replace("Path('/kaggle/working/variant-proof.json')",
                                                      "Path(OUT).with_name('variant-proof.json')")
    trained = args.assets / "trained"
    metrics = json.loads((args.release / "validation.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(dir=args.assets) as name, zipfile.ZipFile(args.official) as archive:
        tmp = Path(name).resolve()
        test_path = tmp / "test.csv"
        (tmp / "train.csv").write_bytes(archive.read("train.csv"))
        test_path.write_bytes(archive.read("test.csv"))
        train = pd.read_csv(tmp / "train.csv", dtype=str)
        g = dict(FAST_COMMIT=True, DATA=str(tmp), V1_TEST_CSV=str(test_path), OUT=str(tmp / "submission.parquet"),
                 pd=pd, np=np, os=os, Path=Path, _local_model_dir=str((args.assets / "qwen3-4b-base").resolve()))
        exec(find("_FA_CFG ="), g)
        exec(preview, g)
        exec(run, g)
        exec(audit_src, g)
        sample = pd.read_parquet(g["OUT"])
        preview_report = dict(g["_fa_report"])
        assert sample.columns.tolist() == ["id", "model"] and sample.id.is_unique and len(sample) == 3
        with np.load(trained / "proxy.npz", allow_pickle=False) as d:
            take = d["folds"] == -1
            np.testing.assert_array_equal(d["ids"], train.id)
            query = train[take].copy()
            query[["id", "text"]].to_csv(test_path, index=False)
            labels = d["labels"].tolist()
            np.savez(tmp / "stack.npz", ids=d["ids"][take], logits=d["stack"][take], labels=labels)
            pd.DataFrame({"id": query.id.tolist(), "model": np.array(labels)[d["original"][take]]}
                         ).to_parquet(g["OUT"], index=False)
            g.update(FAST_COMMIT=False, labels=labels, P_final=d["probability"][take],
                     FINAL_LOGITS=str(tmp / "stack.npz"), _v1_glm_mask=d["protected"][take], NB_T0=time.time())
        if g["_FA_CFG"]["probe_strength"]:
            # Only the audit probe was trained without the 30 held-out prompts.
            with np.load(trained / "probe-audit-weights.npz", allow_pickle=False) as st:
                g["_fa_weights"] = dict(st)
        exec(run, g)
        exec(audit_src, g)
        full = pd.read_parquet(g["OUT"])
        np.testing.assert_array_equal(full.id.astype(str), query.id)
        with np.load(trained / "fusion-predictions.npz", allow_pickle=False) as saved:
            expected = saved["labels"][saved["candidate"][take]]
            np.testing.assert_array_equal(full.model, expected)
        assert len(full) == metrics["reserved_audit"]["rows"]
        proof = {"notebook_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
                 "kaggle_inputs_total": len(pins), "kaggle_inputs_inherited": 44,
                 "glm_dataset_replacements": len(groups),
                 "preview": preview_report, "audit_final_stage": g["_fa_report"],
                 "audit_predictions_equal_validation": True, "kaggle_hidden_rerun": False}
        runtime = {"architecture": platform.machine(), "python": platform.python_version()}
        if preview_report["gpu_rows"]:
            import torch
            runtime.update(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda)
        proof["runtime"] = runtime
        if args.executed_dir:
            work = args.executed_dir
            finished = nbformat.read(work / "FingerprintAgent.executed.ipynb", as_version=4)
            assert [(c.cell_type, c.source) for c in finished.cells] == [(c.cell_type, c.source) for c in nb.cells]
            executed = [c for c in finished.cells if c.cell_type == "code" and c.source.strip()]
            assert all(c.execution_count is not None and all(o.output_type != "error" for o in c.outputs)
                       for c in executed)
            mounts = json.loads((work / "input-check.json").read_text())
            sizes = {f["name"]: f["bytes"] for group in groups.values() for f in group["files"]}
            assert mounts["sources"] == len(pins) and sizes == {n: v["bytes"] for n, v in mounts["glm_files"].items()}
            result = work / "submission.parquet"
            pd.testing.assert_frame_equal(pd.read_parquet(result), sample, check_dtype=False)
            parquet_sha = hashlib.sha256(result.read_bytes()).hexdigest()
            audit = json.loads((work / "variant-proof.json").read_text())
            assert audit["visible_preview"] and audit["sha256"] == parquet_sha
            proof["full_notebook_preview"] = {"executed_code_cells": len(executed), "inputs": mounts["sources"],
                                              "glm_shards": len(sizes), "glm_bytes": sum(sizes.values()),
                                              "rows": len(sample), "predictions_match_replay": True,
                                              "submission_sha256": parquet_sha}
        (args.release / "verification.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
        print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
