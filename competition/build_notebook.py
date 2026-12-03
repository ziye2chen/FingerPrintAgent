"""Build a self-contained private Kaggle notebook from the pinned, attributed V62 source."""
import argparse
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import textwrap

import numpy as np

from validation import V62_SHA, cell, source_notebook


HERE = Path(__file__).resolve().parent
REFERENCE = "https://www.kaggle.com/code/flexonafft/ntl-kiro-reproduction-residual-after-glm"
SLUG = "fingerprint-agent-ntl-calibrated-probe"


def source(name):
    return (HERE / name).read_text(encoding="utf-8")


def functions(name, wanted):
    raw = source(name)
    nodes = [node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    if {n.name for n in nodes} != set(wanted):
        raise ValueError(f"Missing deployment definitions in {name}")
    return "\n\n".join(ast.get_source_segment(raw, n) for n in nodes)


def new_cell(kind, src):
    data = {"cell_type": kind, "metadata": {}, "source": src.strip().splitlines(keepends=True)}
    if kind == "code":
        data.update(outputs=[], execution_count=None)
    return data


def update_mounts(nb, meta):
    groups = json.loads(source("glm-segments.json"))
    refs = {g["replaces"]: g["dataset"] for g in groups.values()}
    pins = {g["replaces_version_id"]: g["version_id"] for g in groups.values()}
    inputs = nb["metadata"]["kaggle"]["dataSources"]
    assert {entry["sourceId"] for entry in inputs if entry["sourceType"] == "datasetVersion"} >= pins.keys()
    assert set(meta["datasetDataSources"]) >= refs.keys()
    for entry in inputs:
        if entry["sourceType"] == "datasetVersion" and entry["sourceId"] in pins:
            entry["sourceId"] = pins[entry["sourceId"]]
    meta["datasetDataSources"] = [refs.get(ref, ref) for ref in meta["datasetDataSources"]]
    sources = {kind + "_sources": meta[kind + "DataSources"]
               for kind in ("competition", "dataset", "kernel", "model")}
    names = dict(refs)
    names.update({a.split("/")[1]: b.split("/")[1] for a, b in refs.items()})
    pattern = re.compile("|".join(re.escape(name) for name in sorted(names, key=len, reverse=True)))
    for i in (6, 21, 27):
        nb["cells"][i]["source"] = pattern.sub(lambda m: names[m[0]], cell(nb, i)).splitlines(keepends=True)
    setup = cell(nb, 27)
    start = setup.index("    def _segs(pattern, n, name):")
    end = setup.index("\n", setup.index("    V1_GLM53 = _segs(", start))
    setup = setup[:start] + '    V1_FLASH, V1_GLM53 = link_segments(_glm_paths, _glm_groups, Path("/kaggle/temp"))' + setup[end:]
    nb["cells"][27]["source"] = setup.splitlines(keepends=True)
    preflight = (source("kaggle_inputs.py") + "\n_sources = " + repr(sources) +
                 "\n_glm_groups = " + repr(groups) + '''
adapted_pb115_dir, _glm_paths = check_inputs(Path("/kaggle/input"), _sources, _glm_groups)
_input_report = {
    "sources": sum(map(len, _sources.values())),
    "pb115": str(adapted_pb115_dir),
    "glm_files": {name: {"path": str(p), "bytes": p.stat().st_size} for name, p in sorted(_glm_paths.items())},
}
Path("/kaggle/working/input-check.json").write_text(json.dumps(_input_report, indent=2))
print(f"Verified {len(_glm_paths)} GGUF v3 shards and {_input_report['sources']} Kaggle inputs.", flush=True)
''')
    # Run before even the preview's first parquet write. Replace V62's three overlapping checks.
    nb["cells"][2:6] = [new_cell("code", preflight), nb["cells"][2]]


def runtime_source(config, weight_bytes):
    helpers = "\n\n".join([
        "import time\nimport numpy as np\nfrom scipy.special import softmax",
        source("activation_probe.py").split('if __name__ == "__main__":')[0],
        functions("reranker.py", ["typical_logits", "typography_mask"]),
        functions("probe_fusion.py", ["prepare", "apply_votes", "normalized_votes"]),
        functions("inference.py", ["predict_documents"])])
    if weight_bytes:
        payload = "\n".join(textwrap.wrap(base64.b64encode(weight_bytes).decode(), 120))
        state = ("_packed = base64.b64decode('''\n" + payload + "\n''')\n"
                 + "assert hashlib.sha256(_packed).hexdigest() == " + repr(hashlib.sha256(weight_bytes).hexdigest())
                 + "\nwith np.load(io.BytesIO(_packed), allow_pickle=False) as _state:\n"
                   "    _fa_weights = dict(_state)\ndel _packed")
    else:
        state = "_fa_weights = None"
    setup = "import base64, hashlib, io, json, time\nimport numpy as np\n" + state + "\n_FA_CFG = " + repr(config)
    run = '''
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from scipy.special import softmax
from fingerprint_probe import predict_documents

_fa_frame = pd.read_parquet(OUT)
_fa_query = pd.read_csv(V1_TEST_CSV, dtype={"id": str})
_fa_labels = sorted(pd.read_csv(Path(DATA) / "train.csv", usecols=["model"]).model.unique())
assert _fa_frame.columns.tolist() == ["id", "model"] and _fa_query.id.is_unique
assert _fa_frame.id.astype(str).tolist() == _fa_query.id.tolist()
assert _fa_frame.model.isin(_fa_labels).all()
_fa_original = np.searchsorted(_fa_labels, _fa_frame.model)
if FAST_COMMIT:
    np.testing.assert_array_equal(_cpu.classes_, _fa_labels)
    _fa_p = softmax(2. * _cpu.decision_function(_tf.transform(_fa_query.text.fillna(""))), axis=1)
    _fa_protected = np.zeros(len(_fa_p), dtype=bool)
    _fa_deadline = None
else:
    with np.load(FINAL_LOGITS, allow_pickle=False) as _fa_cache:
        assert _fa_cache["ids"].astype(str).tolist() == _fa_query.id.tolist()
    np.testing.assert_array_equal(_fa_labels, labels)
    _fa_p, _fa_protected = P_final, _v1_glm_mask
    _fa_deadline = NB_T0 + 9 * 3600 - 90

def _fa_model_dir():
    if not FAST_COMMIT:
        return model_dir("/qwen-3/", "/4b-base/")
    roots = [Path("/kaggle/input/models/qwen-lm/qwen-3"), Path("/kaggle/input/qwen-3")]
    hits = sorted(p.parent for root in roots if root.is_dir() for p in root.rglob("config.json")
                  if "/4b-base/" in p.as_posix().lower())
    if not hits:
        hits = sorted(p.parent for p in Path("/kaggle/input").glob("**/4b-base/**/config.json")
                      if "/qwen-3/" in p.as_posix().lower())
    if not hits:
        raise FileNotFoundError("Qwen3-4B-Base input is missing")
    return str(hits[0])

_fa_result, _fa_report = predict_documents(_fa_query.text.fillna("").tolist(), _fa_labels, _fa_p,
    _fa_original, _fa_protected, _FA_CFG, _fa_weights, _fa_model_dir, _fa_deadline, verify_gpu=FAST_COMMIT)
_fa_frame["model"] = np.asarray(_fa_labels)[_fa_result]
_fa_tmp = Path(OUT).with_suffix(".next.parquet")
_fa_frame.to_parquet(_fa_tmp, index=False)
_fa_tmp.replace(OUT)
_fa_report.update(visible_preview=bool(FAST_COMMIT), config=_FA_CFG)
Path(OUT).with_name("fingerprint-run.json").write_text(json.dumps(_fa_report))
print("Fingerprint Agent", _fa_report, flush=True)
'''
    return helpers, setup, textwrap.dedent(run)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--release", type=Path, required=True)
    args = p.parse_args()
    nb, meta = source_notebook(args.assets / "reference-v62-response.json")
    report = json.loads((args.release / "validation.json").read_text(encoding="utf-8"))
    cfg = report["selected"]
    assert hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest() == report["configuration_sha256"]
    weights = None
    if cfg["probe_strength"]:
        heads = ["official"] if cfg["external_share"] == 0 else (
            ["external"] if cfg["external_share"] == 1 else ["external", "official"])
        with np.load(args.assets / "trained" / "probe-weights.npz", allow_pickle=False) as archive:
            kept = {k: archive[k] for k in archive.files if k == "labels" or k.split("_", 1)[0] in heads}
        buf = io.BytesIO()
        np.savez_compressed(buf, **kept)
        weights = buf.getvalue()
    helpers, setup, run = runtime_source(cfg, weights)
    introduction = (
        "# Fingerprint Agent · Name That LLM\n\n"
        "Adds a batch prior correction and a prompt-conditioned Qwen activation probe to "
        f"[flexonafft’s V62 notebook]({REFERENCE}). The selected settings are recorded in "
        "`fingerprint-run.json`. The upstream notebook and its attribution cells follow below. "
        "The final stage keeps the upstream GLM protections and typography constraints.\n\n"
        "V62 reference source SHA-256: `" + V62_SHA + "`. "
        "The score 0.730 belongs to the upstream notebook.")
    audit = cell(nb, 32).replace("variant='v49'", "variant='fingerprint-agent-calibrated-probe'")
    nb["cells"][32] = new_cell("code", audit)
    nb["cells"][32:32] = [new_cell("code", "%%writefile fingerprint_probe.py\n" + helpers),
                          new_cell("code", setup), new_cell("code", run)]
    update_mounts(nb, meta)
    introduction += ("\n\nThe 25 GLM weight shards are mounted from tbn12321’s mirrors of jinghengwu’s "
                     "original datasets. The preview checks their filenames, byte sizes and GGUF headers. "
                     "See `input-check.json` in the notebook output.")
    nb["cells"].insert(0, new_cell("markdown", introduction))
    nb["metadata"]["fingerprint_agent"] = {"reference": REFERENCE, "version": 62, "sha256": V62_SHA,
                                          "configuration": cfg, "upstream_public_score": .730}
    # The source declares 4.4 but already contains cell IDs introduced in 4.5.
    nb["nbformat_minor"] = max(nb["nbformat_minor"], 5)
    for i, c in enumerate(nb["cells"]):
        c.setdefault("id", f"fingerprint-{i:03d}")
    name = "FingerprintAgent.ipynb"
    path = args.release / name
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    template = dict(id="YOUR-KAGGLE-USERNAME/" + SLUG, title="Fingerprint Agent NTL Calibrated Probe",
                    code_file=name, language="python", kernel_type="notebook", is_private=True,
                    enable_gpu=True, enable_internet=False, machine_shape=meta["machineShape"],
                    docker_image_pinning_type="original", docker_image=meta["dockerImage"],
                    competition_sources=meta["competitionDataSources"], dataset_sources=meta["datasetDataSources"],
                    kernel_sources=meta["kernelDataSources"], model_sources=meta["modelDataSources"])
    assert len(nb["metadata"]["kaggle"]["dataSources"]) == 47
    (args.release / "kernel-metadata.template.json").write_text(json.dumps(template, indent=2), encoding="utf-8")
    print(name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
