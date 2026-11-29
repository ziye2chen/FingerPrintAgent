"""Select and audit a prior correction and Qwen activation probe on frozen ensemble predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from probe_fusion import apply_votes, normalized_votes, prepare
from train_candidate import metrics
from train_sequence import competition_train
from validation import (SPLIT_SEED, TRAIN_SHA, V62_SHA, after_prefix, public_base, reference_modules,
                        replay, source_notebook)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    args = parser.parse_args()
    root, trained = args.assets, args.assets / "trained"
    train = competition_train(args.official)
    labels = sorted(train.model.unique())
    y = np.searchsorted(labels, train.model)
    groups = train.prompt_id.to_numpy()
    d = dict(np.load(trained / "proxy.npz", allow_pickle=False))
    np.testing.assert_array_equal(d["ids"], train.id)
    np.testing.assert_array_equal(d["labels"], labels)
    folds, ll = d["folds"], d["pb_log_probability"]
    dev, audit = folds >= 0, folds == -1
    with np.load(trained / "probe-scores.npz", allow_pickle=False) as a:
        np.testing.assert_array_equal(a["ids"], train.id)
        independent = {share: normalized_votes(a["official"], a["external"], share) for share in (0., .5, 1.)}
        standalone = {key: float(balanced_accuracy_score(y[dev], a[key][dev].argmax(1)))
                      for key in ("official", "external")}
    nb, _ = source_notebook(root / "reference-v62-response.json")
    stage, model = reference_modules(nb)
    settings = [(prior, weight, share) for prior in (0., .25, .5, 1.)
                for weight in (0., .08, .16, .30, .50) for share in ((.5,) if weight == 0 else (0., .5, 1.))]
    trials = {cfg: [] for cfg in settings}
    original_scores = []
    def apply_fold(prob, orig, protected, mask, prior, weights):
        z, permitted, eligible = prepare(train.text[mask].tolist(), labels, prob, orig, protected, prior)
        return {cfg: apply_votes(orig, z, permitted, eligible, independent[cfg[2]][mask], cfg[1])
                for cfg in weights}
    with tempfile.TemporaryDirectory(dir=root) as work, threadpool_limits(limits=1, user_api="blas"):
        for stack_share in (.5, .35, .65):
            raw = public_base(root / "calibration", train, labels, y, stack_share)
            base = d["original"].copy()
            changes = {cfg: base.copy() for cfg in settings}
            for fold in range(5):
                va, fit = folds == fold, dev & (folds != fold)
                if stack_share == .5:
                    prob, orig, protected = d["probability"][va], base[va], d["protected"][va]
                else:
                    post, sel = after_prefix(raw[va], ll[va], labels, stage, model)
                    prob, orig, protected = replay(nb, train[fit], train[va], labels, raw[va], post, sel, work)
                    base[va] = orig
                for prior in (0., .25, .5, 1.):
                    grid = [cfg for cfg in settings if cfg[0] == prior]
                    for cfg, pred in apply_fold(prob, orig, protected, va, prior, grid).items():
                        changes[cfg][va] = pred
            original_ba = balanced_accuracy_score(y[dev], base[dev])
            original_scores.append(float(original_ba))
            for cfg in settings:
                trials[cfg].append(float(balanced_accuracy_score(y[dev], changes[cfg][dev]) - original_ba))
        # Prefer a simple correction when the GPU buys less than two development examples on average.
        def criterion(cfg):
            mean = np.mean(trials[cfg])
            return (mean - (1.5 / sum(dev) if cfg[1] else 0), min(trials[cfg]), -cfg[1], -cfg[0])
        cfg = max(settings, key=criterion)
        chosen = dict(prior_strength=cfg[0], probe_strength=cfg[1], external_share=cfg[2])
        lock = json.dumps(chosen, sort_keys=True).encode()
        (trained / "fusion-choice.json").write_bytes(lock)
        candidate = d["original"].copy()
        prior_only = candidate.copy()
        for k in (0, 1, 2, 3, 4, -1):
            mask = folds == k
            cfg_cpu = (cfg[0], 0., .5)
            pred = apply_fold(d["probability"][mask], d["original"][mask], d["protected"][mask],
                              mask, cfg[0], [cfg, cfg_cpu])
            candidate[mask], prior_only[mask] = pred[cfg], pred[cfg_cpu]
    report = {"reference_v62_source_sha256": V62_SHA, "official_train_sha256": TRAIN_SHA,
              "reference_public_score": .730, "candidate_public_score": None, "split_seed": SPLIT_SEED,
              "selected": chosen, "configuration_sha256": hashlib.sha256(lock).hexdigest(),
              "proxy": "Three public OOF/external stack blends plus fold-trained PB115 likelihoods and the V62 final decision cell. Official train labels only.",
              "proxy_stack_shares": [.5, .35, .65], "development_baseline_ba": original_scores,
              "matched_development_deltas": trials[cfg], "probe_standalone_development_ba": standalone,
              "development": metrics(y[dev], d["original"][dev], candidate[dev], groups[dev]),
              "development_folds": [
                  metrics(y[folds == k], d["original"][folds == k], candidate[folds == k], groups[folds == k])
                  for k in range(5)],
              "reserved_audit": metrics(y[audit], d["original"][audit], candidate[audit], groups[audit]),
              "prior_only_audit": metrics(y[audit], d["original"][audit], prior_only[audit], groups[audit]),
              "external_probe_rows": 18000, "official_prompt_groups": 150, "development_settings": len(settings)}
    np.savez_compressed(trained / "fusion-predictions.npz", ids=d["ids"], folds=folds, target=y,
                        baseline=d["original"], candidate=candidate, labels=labels)
    (trained / "fusion-grid.json").write_text(json.dumps([dict(prior=k[0], weight=k[1], share=k[2], deltas=v)
                                                           for k, v in trials.items()], indent=2))
    args.release.mkdir(parents=True, exist_ok=True)
    (args.release / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("selected", "matched_development_deltas",
                                              "development", "reserved_audit")}, indent=2))


if __name__ == "__main__":
    main()
