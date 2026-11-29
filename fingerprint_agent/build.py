"""Fit the tools, select a policy on development prompts, then evaluate the frozen release."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from .controller import POLICIES, VARIANTS, attribute
from .data import describe_splits, read_passages, split_prompts, text_key
from .models import FingerprintTools
from .research import CALL_PENALTY, Development, analyze_errors, metrics, research

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS = PROJECT / "artifacts"
SEED = 20261129
RESEARCH_BUDGET = 3


def write_json(path: Path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def current_release(root: Path) -> Path:
    pointer = root / "current.json"
    if not pointer.is_file():
        raise FileNotFoundError("找不到已构建的版本，请先运行 build。")
    release = read_json(pointer)["release"]
    if not isinstance(release, str) or len(release) != 12 or any(c not in "0123456789abcdef" for c in release):
        raise ValueError("Invalid release identifier.")
    return root / "releases" / release


def development_cache(tools, rows):
    texts = [r.text for r in rows]
    signals = {kind: tools.predict_many(texts, kind) for kind in ("light", "strong")}
    signals["retrieval"] = np.array([tools.retrieve(t)[0] for t in texts])
    return Development(tools.labels, np.array([tools.labels.index(r.model) for r in rows]), signals)


def benchmark(tools, rows, policy):
    labels = tools.labels
    truth = np.array([labels.index(r.model) for r in rows])
    outcomes = {name: {"pred": [], "calls": [], "ms": [], "stops": Counter()} for name in VARIANTS}
    # Warm each tool once. Rotate variant order per passage to share cache/warmup effects.
    attribute(tools, tools.references[0].text, policy, variant="fixed")
    for i, row in enumerate(rows):
        shift = i % len(VARIANTS)
        for variant in VARIANTS[shift:] + VARIANTS[:shift]:
            result = attribute(tools, row.text, policy, variant=variant)
            record = outcomes[variant]
            record["pred"].append(labels.index(result["model"]))
            record["calls"].append(result["calls"])
            record["ms"].append(result["elapsed_ms"])
            record["stops"][result["stop"]] += 1
    report = {}
    for name, record in outcomes.items():
        values = metrics(truth, np.array(record["pred"]), record["calls"], labels)
        values.update({"avg_ms": float(np.mean(record["ms"])), "p95_ms": float(np.percentile(record["ms"], 95)),
                       "stops": dict(record["stops"]), "errors": analyze_errors(values, labels)})
        report[name] = values
    return report


def example_rows(development):
    # Fixed ID ordering across distinct prompts. Selection never consults prediction correctness.
    examples, seen = [], set()
    for r in development:
        if r.prompt_id not in seen:
            examples.append({"id": r.id, "text": r.text, "label": r.model, "prompt_id": r.prompt_id})
            seen.add(r.prompt_id)
        if len(examples) == 6:
            break
    return examples


def build(source: Path, support_path: Path | None, root: Path, seed=SEED):
    rows = read_passages(source)
    splits = split_prompts(rows, seed)
    candidates = {r.model for r in rows}
    all_keys = {text_key(r.text) for r in rows}
    extra = read_passages(support_path) if support_path else []
    support = [r for r in extra if r.model in candidates and text_key(r.text) not in all_keys]
    digest = hashlib.sha256(f"v1/{seed}/{RESEARCH_BUDGET}/{sklearn.__version__}".encode())
    for mod in ("models", "controller", "research", "data", "build"):
        digest.update(Path(__file__).with_name(mod + ".py").read_text(encoding="utf-8").encode())
    for r in rows + support:
        digest.update(json.dumps([r.id, r.prompt_id, r.model, r.text], ensure_ascii=False).encode())
    release = digest.hexdigest()[:12]
    root = root.resolve()
    releases = root / "releases"
    releases.mkdir(parents=True, exist_ok=True)
    destination = releases / release
    if not destination.exists():
        with tempfile.TemporaryDirectory(prefix=".building-", dir=root) as tmp, threadpool_limits(limits=1):
            stage = Path(tmp) / release
            stage.mkdir()
            print("Fitting classifiers and training reference index...", flush=True)
            started = perf_counter()
            tools = FingerprintTools().fit(splits["train"], support)
            train_seconds = round(perf_counter() - started, 2)
            joblib.dump(tools, stage / "tools.joblib", compress=3)
            dev = development_cache(tools, splits["development"])
            dev.save(stage / "development.npz")
            experiments = {s: research(dev, strategy=s, budget=RESEARCH_BUDGET)
                           for s in ("guided", "fixed", "no_memory")}
            winner = experiments["guided"]["winner"]
            manifest = {"release": release, "source": source.name, "seed": seed,
                        "labels": tools.labels, "splits": describe_splits(splits),
                        "support_rows": len(support), "support_by_model": dict(sorted(Counter(r.model for r in support).items())),
                        "training_seconds": train_seconds, "research_budget": RESEARCH_BUDGET,
                        "selected_policy": winner, "call_penalty": CALL_PENALTY,
                        "sklearn": sklearn.__version__, "python": platform.python_version(),
                        "timing_platform": platform.system() + " " + platform.machine(),
                        "official_rows": len(rows), "official_prompts": len({r.prompt_id for r in rows})}
            write_json(stage / "manifest.json", manifest)
            write_json(stage / "examples.json", example_rows(splits["development"]))
            # The policy is frozen above. No held-out results feed back into this search.
            print(f"Frozen development winner: {winner}. Running the held-out comparison...", flush=True)
            heldout = benchmark(tools, splits["heldout"], POLICIES[winner])
            write_json(stage / "report.json", {"release": release, "policy": winner,
                       "research": experiments, "heldout": heldout, "labels": tools.labels})
            try:
                stage.rename(destination)
            except OSError:
                if not (destination / "report.json").is_file():
                    raise
    with tempfile.NamedTemporaryFile("w", suffix=".tmp", dir=root, delete=False, encoding="utf-8") as file:
        json.dump({"release": release}, file)
    os.replace(file.name, root / "current.json")
    return destination
