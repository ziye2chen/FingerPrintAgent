"""Audit the V1 shortlist and test a matched-prompt GPT sibling classifier on development rows."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import LinearSVC

from sequence_head import counts, transform_counts
from train_sequence import competition_train, text_key


GPT = ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]
POOL_FLAGS = ["flag_kb_proxy", "flag_gemini37_routing_risk", "flag_near_train_prompt",
              "flag_train_prompt_regen", "flag_kb_proxy_after_ruling"]


def gpt_panel(pool_path, official_text):
    keys = ["source_dataset", "prompt_canon"]
    columns = keys + POOL_FLAGS + ["id", "text", "model", "gen_served_model", "prompt_evidence",
                                   "panel_labels", "n_words", "max_cos_train"]
    rows = pd.read_parquet(pool_path, columns=columns, filters=[("model", "in", GPT)])
    served = rows.gen_served_model.fillna("").str.rsplit("/", n=1).str[-1]
    keep = (served.eq(rows.model) & rows.prompt_evidence.isin(["own_bank", "own_text"])
            & rows.prompt_canon.notna() & rows.prompt_canon.ne("") & (rows.panel_labels >= 4)
            & rows.n_words.between(35, 320) & (rows.max_cos_train < .38)
            & ~rows[POOL_FLAGS].any(axis=1))
    rows = rows.loc[keep, keys + ["id", "model", "text"]].copy()
    rows["text_key"] = rows.text.map(text_key)
    rows = rows[~rows.text_key.isin(set(map(text_key, official_text)))]
    rows = rows.drop_duplicates("text_key", keep=False).sort_values("id")
    rows = rows.drop_duplicates(keys + ["model"])
    panel = rows.pivot(index=keys, columns="model", values="id")[GPT].dropna()
    panel = panel.reset_index().sort_values(keys).drop_duplicates("prompt_canon")
    if panel.empty:
        raise ValueError("No complete same-source prompt panels for the three GPT models.")
    return panel, rows.set_index("id").text


def shortlist_audit(labels, truth, first, alternatives, protected):
    wrong = first != truth
    pairs = Counter(tuple(sorted((labels[a], labels[b]))) for a, b in zip(truth[wrong], first[wrong]))
    providers = {"gpt": "OpenAI", "claude": "Anthropic", "gemini": "Google",
                 "glm": "ZAI", "kimi": "Moonshot AI", "qwen3.8": "Qwen"}
    families = Counter()
    for (a, b), n in pairs.items():
        families[tuple(sorted((providers[a.split("-")[0]], providers[b.split("-")[0]])))] += n
    coverage = {}
    for k in (1, 2, 3):
        found = ~wrong | (alternatives[:, :k-1] == truth[:, None]).any(axis=1)
        recall = np.bincount(truth, weights=found) / np.bincount(truth)
        coverage[str(k)] = {"rows": int(found.sum()), "balanced_recall": float(recall.mean())}
    names = np.asarray(labels)
    first_name, second_name, truth_name = names[first], names[alternatives[:, 0]], names[truth]
    gemini_pair = ["gemini-3.7-flash", "gemini-3.8-flash"]
    claude_first, claude_second = np.char.startswith(first_name, "claude-"), np.char.startswith(second_name, "claude-")
    glm_first, glm_second = np.char.startswith(first_name, "glm-"), np.char.startswith(second_name, "glm-")
    routes = {
        "gemini_37_38": np.isin(first_name, gemini_pair) & np.isin(second_name, gemini_pair),
        "gpt_56_trio": np.isin(first_name, GPT) & np.isin(second_name, GPT),
        "claude_glm": (claude_first & glm_second) | (glm_first & claude_second),
    }
    can_recover = wrong & (alternatives[:, 0] == truth)
    oracle = np.where(np.logical_or.reduce(list(routes.values())) & can_recover, truth, first)
    claude_as_glm = np.char.startswith(truth_name, "claude-") & glm_first
    return {
        "rows": len(truth), "errors": int(wrong.sum()), "shortlist_coverage": coverage,
        "within_provider_errors": sum(n for (a, b), n in families.items() if a == b),
        "routed_top_two": {k: {"rows": int(mask.sum()), "recoverable_errors": int((mask & can_recover).sum())}
                           for k, mask in routes.items()},
        "oracle_balanced_accuracy_for_only_these_swaps": float(balanced_accuracy_score(truth, oracle)),
        "claude_predicted_glm": int(claude_as_glm.sum()),
        "claude_predicted_glm_with_glm_protection": int((claude_as_glm & protected).sum()),
        "confusions": [{"a": a, "b": b, "errors": n} for (a, b), n in pairs.most_common()],
        "provider_confusions": [{"a": a, "b": b, "errors": n} for (a, b), n in families.most_common()],
    }


def pilot(panel, corpus, texts, labels, truth, first, other, probability, folds):
    # One document per model per prompt. IDF and decision thresholds use external text only.
    rows = corpus.loc[panel[GPT].to_numpy().ravel()].tolist()
    external = counts(rows)
    df = np.bincount(external.indices, minlength=external.shape[1])
    idf = np.log((1. + len(rows)) / (1. + df)) + 1.
    external = transform_counts(external, idf)
    output = first.copy()
    idx = np.arange(len(first))
    margin = abs(probability[idx, first] - probability[idx, other])
    routed = np.zeros(len(first), dtype=bool)
    features = transform_counts(counts(texts), idf)
    for a, b in combinations(range(len(GPT)), 2):
        ia, ib = labels.index(GPT[a]), labels.index(GPT[b])
        mask = (((first == ia) & (other == ib)) | ((first == ib) & (other == ia))) & (margin <= .10)
        routed |= mask
        if not mask.any():
            continue
        xa, xb = external[a::len(GPT)], external[b::len(GPT)]
        delta = xb - xa
        signed = np.r_[np.ones(len(panel)), -np.ones(len(panel))]
        model = LinearSVC(C=1., fit_intercept=False, dual=True, random_state=42)
        model.fit(vstack([delta, -delta]), signed)
        mid = .5 * (model.decision_function(xa).mean() + model.decision_function(xb).mean())
        output[mask] = np.where(model.decision_function(features[mask]) > mid, ib, ia)
    net_correct = (output == truth).astype(int) - (first == truth)
    return {
        "models": GPT, "prompts": len(panel), "external_passages": len(rows),
        "prompts_by_source": panel.source_dataset.value_counts().to_dict(),
        "max_absolute_proxy_probability_gap": .10, "routed": int(routed.sum()),
        "changed": int((first != output).sum()),
        "corrected": int(((first != truth) & (output == truth)).sum()),
        "spoiled": int(((first == truth) & (output != truth)).sum()),
        "development_balanced_accuracy": float(balanced_accuracy_score(truth, output)),
        "net_correct_by_development_fold": [int(net_correct[folds == k].sum()) for k in sorted(np.unique(folds))],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train = competition_train(args.official)
    with (np.load(args.trained / "fusion-predictions.npz") as v,
          np.load(args.trained / "proxy.npz") as proxy):
        for key in ("ids", "labels", "folds"):
            np.testing.assert_array_equal(v[key], proxy[key])
        np.testing.assert_array_equal(v["ids"], train.id)
        np.testing.assert_array_equal(v["labels"][v["target"]], train.model)
        dev = v["folds"] >= 0
        folds, truth, first = v["folds"][dev], v["target"][dev], v["candidate"][dev]
        probability, labels = proxy["probability"][dev], v["labels"].tolist()
        protected = proxy["protected"][dev]
    scores = probability.copy()
    scores[np.arange(len(first)), first] = -np.inf
    alternatives = np.argsort(-scores, axis=1, kind="stable")
    report = shortlist_audit(labels, truth, first, alternatives, protected)
    report["split"] = "Development only. Candidate from frozen V1 proxy. Alternatives from its V62 proxy probabilities."
    report["development_prompts"] = int(train.loc[dev, "prompt_id"].nunique())
    panel, corpus = gpt_panel(args.pool, train.text)
    report["matched_gpt_pilot"] = pilot(panel, corpus, train.loc[dev, "text"].tolist(), labels, truth,
                                        first, alternatives[:, 0], probability, folds)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
