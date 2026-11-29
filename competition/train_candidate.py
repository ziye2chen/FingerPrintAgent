"""Choose the queue and sibling correction on 120 prompts, then evaluate 30 reserved prompts once."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from reranker import fit_offsets, rerank, routes, surface_features
from train_sequence import competition_train
from validation import (SPLIT_SEED, TRAIN_SHA, V62_SHA, after_prefix, reference_modules, replay,
                        source_notebook, split_prompts)


def metrics(y, before, after, groups):
    old = before == y
    new = after == y
    lengths = np.bincount(y)
    w = 1. / lengths[y] / len(lengths)
    gb = np.unique(groups, return_inverse=True)[1]
    group_deltas = np.bincount(gb, weights=(new.astype(float) - old) * w)
    rng = np.random.default_rng(239)
    # Resample whole prompts. Each prompt contains all 18 models except for one missing row.
    samples = rng.choice(group_deltas, (4000, len(group_deltas)), replace=True).sum(1)
    return {"rows": len(y), "prompts": len(group_deltas),
            "baseline_ba": float(balanced_accuracy_score(y, before)),
            "candidate_ba": float(balanced_accuracy_score(y, after)),
            "changed": int((before != after).sum()), "corrected": int((~old & new).sum()),
            "spoiled": int((old & ~new).sum()), "delta_ci95": np.quantile(samples, [.025, .975]).tolist()}


def queue_proxy(train, nb, stage, model, labels, data, alpha, coverage, work, fold_values):
    p = data["probability"].copy()
    orig, protected = data["original"].copy(), data["protected"].copy()
    if alpha == 0 and coverage == .4:
        return p, orig, protected
    folds = data["folds"]
    for k in fold_values:
        fit, test = (folds >= 0) & (folds != k), folds == k
        post, selected = after_prefix(data["stack"][test], data["pb_log_probability"][test],
                                      labels, stage, model, alpha, coverage, train.text[test])
        p[test], orig[test], protected[test] = replay(nb, train[fit], train[test], labels,
                                                       data["stack"][test], post, selected, work)
    return p, orig, protected


def choose_head(name, x, prob, before, z, allowed, eligible, y, labels, folds):
    dev = folds >= 0
    # Include the unmodified decisions. Rank equal accuracy by fewer changed decisions.
    best = (balanced_accuracy_score(y[dev], before[dev]), 0)
    selected = {"features": name, "penalty": 240., "strength": 0.}
    trials = []
    for penalty in (80., 240., 720.):
        pred = {a: before.copy() for a in (.35, .70, 1.)}
        for k in range(5):
            fit, test = dev & (folds != k), folds == k
            state = fit_offsets(x[fit], prob[fit], y[fit], labels, penalty)
            for a, result in pred.items():
                result[test] = rerank(x[test], labels, z[test], allowed[test], before[test], eligible[test],
                                      state, a)
        for a, result in pred.items():
            ba = balanced_accuracy_score(y[dev], result[dev])
            changed = int((before[dev] != result[dev]).sum())
            trials.append({"penalty": penalty, "strength": a, "ba": ba, "changed": changed})
            if (ba, -changed) > best:
                best = (ba, -changed)
                selected = {"features": name, "penalty": penalty, "strength": a}
    return best, selected, trials


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--official", required=True, type=Path)
    p.add_argument("--release", required=True, type=Path)
    args = p.parse_args()
    root, out = args.assets, args.assets / "trained"
    train = competition_train(args.official)
    labels = sorted(train.model.unique())
    y = np.searchsorted(labels, train.model)
    groups = train.prompt_id.to_numpy()
    text = train.text.tolist()
    def aligned(name, key):
        with np.load(out / name, allow_pickle=False) as a:
            np.testing.assert_array_equal(a["ids"], train.id)
            return a[key]
    data = dict(np.load(out / "proxy.npz", allow_pickle=False))
    np.testing.assert_array_equal(data["ids"], train.id)
    np.testing.assert_array_equal(data["labels"], labels)
    folds = data["folds"]
    np.testing.assert_array_equal(folds, split_prompts(train))
    dev, audit = folds >= 0, folds == -1
    assert not set(groups[dev]) & set(groups[audit])
    seq = aligned("sequence-official.npz", "logits")
    qwen = aligned("qwen-official.npz", "features")
    cpu = np.column_stack([seq, surface_features(text)])
    features = {"cpu": cpu, "qwen": np.column_stack([cpu, qwen])}
    nb, _ = source_notebook(root / "reference-v62-response.json")
    stage, model = reference_modules(nb)
    report = {"official_train_sha256": TRAIN_SHA, "reference_v62_source_sha256": V62_SHA,
              "split_seed": SPLIT_SEED, "reference_public_score": .730, "candidate_public_score": None,
              "proxy": "Frozen public OOF and external-only logits plus prompt-split PB115; V62 final decision cell replayed.",
              "dev_queue": [], "dev_heads": {}}
    baseline = data["original"]
    with tempfile.TemporaryDirectory(dir=root) as work, threadpool_limits(limits=1, user_api="blas"):
        queue_alpha = 0.
        best_queue = balanced_accuracy_score(y[dev], baseline[dev])
        for alpha in (0., .5, 1.):
            _, candidate, _ = queue_proxy(train, nb, stage, model, labels, data, alpha, .4, work, range(5))
            row = metrics(y[dev], baseline[dev], candidate[dev], groups[dev])
            row["alpha"] = alpha
            report["dev_queue"].append(row)
            if row["candidate_ba"] > best_queue:
                queue_alpha, best_queue = alpha, row["candidate_ba"]
        # The audit fold is evaluated only after choices are frozen on development data.
        prob, before, protected = queue_proxy(train, nb, stage, model, labels, data, queue_alpha,
                                              .4, work, range(5))
        z, allowed, eligible = routes(text, labels, prob, before, protected)
        best_head = None
        for name, x in features.items():
            score, chosen, trials = choose_head(name, x, prob, before, z, allowed, eligible, y, labels, folds)
            report["dev_heads"][name] = {"selected": chosen, "ba": score[0], "trials": trials}
            # Require at least two extra correct development rows to add a second GPU pass.
            if best_head is None or score[0] > best_head[0] + 1.5 / sum(dev):
                best_head = (score[0], chosen)
        cfg = best_head[1]
        x = features[cfg["features"]]
        report["selected"] = {**cfg, "queue_alpha": queue_alpha}
        lock = json.dumps(report["selected"], sort_keys=True).encode()
        report["configuration_sha256"] = hashlib.sha256(lock).hexdigest()
        args.release.mkdir(parents=True, exist_ok=True)
        (out / "locked-choice.json").write_bytes(lock)
        p_a, b_a, pr_a = queue_proxy(train, nb, stage, model, labels, data, queue_alpha, .4, work, [-1])
        prob[audit], before[audit], protected[audit] = p_a[audit], b_a[audit], pr_a[audit]
        z, allowed, eligible = routes(text, labels, prob, before, protected)
        def predict(fit, test):
            st = fit_offsets(x[fit], prob[fit], y[fit], labels, cfg["penalty"])
            return rerank(x[test], labels, z[test], allowed[test], before[test], eligible[test], st,
                          cfg["strength"])
        candidate = before.copy()
        for k in range(5):
            mask = folds == k
            candidate[mask] = predict(dev & ~mask, mask)
        candidate[audit] = predict(dev, audit)
        report["development"] = metrics(y[dev], baseline[dev], candidate[dev], groups[dev])
        report["development_folds"] = [
            metrics(y[folds == k], baseline[folds == k], candidate[folds == k], groups[folds == k])
            for k in range(5)]
        report["reserved_audit"] = metrics(y[audit], baseline[audit], candidate[audit], groups[audit])
        report["queue_only_audit"] = metrics(y[audit], baseline[audit], before[audit], groups[audit])
        report["routed_audit"] = int(eligible[audit].sum())
        selected_state = fit_offsets(x, prob, y, labels, cfg["penalty"])
        with np.load(out / "sequence.npz", allow_pickle=False) as seq_state:
            np.testing.assert_array_equal(seq_state["labels"], labels)
            selected_state.update(dict(seq_state))
        selected_state["strength"] = np.array(cfg["strength"])
        selected_state["use_qwen"] = np.array(cfg["features"] == "qwen")
        np.savez_compressed(out / "candidate.npz", **selected_state)
        np.savez_compressed(out / "paired-predictions.npz", ids=train.id.to_numpy(dtype=str), folds=folds,
                            target=y, baseline=baseline, candidate=candidate, labels=labels)
        print(json.dumps({k: report[k] for k in ("selected", "development", "reserved_audit")}, indent=2))
        (args.release / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
