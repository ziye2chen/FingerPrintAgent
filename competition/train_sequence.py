"""Train the small corpus head and cache its independent predictions on official train."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from sequence_head import counts, sequence_scores, transform_counts


def competition_train(archive):
    with zipfile.ZipFile(archive) as z:
        with z.open("train.csv") as f:
            return pd.read_csv(f, dtype=str)


def text_key(s):
    return hashlib.sha256(" ".join(s.casefold().split()).encode()).digest()


def external_training_pool(train, pool):
    labels = np.array(sorted(train.model.unique()))
    keep = (pool.model.isin(labels) & (pool.panel_labels >= 4) & pool.n_words.between(35, 320)
            & (pool.max_cos_train < .38) & ~pool.flag_kb_proxy & ~pool.flag_gemini37_routing_risk
            & ~pool.flag_near_train_prompt & ~pool.flag_train_prompt_regen & ~pool.flag_kb_proxy_after_ruling)
    pool = pool.loc[keep, ["id", "model", "text", "source_dataset", "prompt_canon"]].copy()
    pool["text_key"] = pool.text.map(text_key)
    official_keys = set(train.text.map(text_key))
    pool = pool[~pool.text_key.isin(official_keys)].drop_duplicates("text_key", keep=False)
    # Limit the contribution of each collection, then balance the number of documents per writer.
    pool = pool.sort_values("text_key").groupby(["model", "source_dataset"], sort=False).head(650)
    pool = pool.groupby("model", sort=False).head(3200).sort_values("text_key")
    if set(pool.model) != set(labels):
        raise ValueError("One or more authors have no eligible external text.")
    return pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--write-probe-corpus", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train = competition_train(args.official)
    pool = external_training_pool(train, pd.read_parquet(args.pool))
    labels = np.array(sorted(train.model.unique()))
    if args.write_probe_corpus:
        selected = pool.groupby("model", sort=False).head(1000)
        assert selected.id.is_unique
        selected[["id", "text", "model", "source_dataset", "prompt_canon"]].to_csv(
            args.out / "probe-corpus.csv", index=False)
        print(f"Selected {len(selected)} external documents for the activation probe", flush=True)
        return
    print(f"Fitting on {len(pool)} external paragraphs", flush=True)
    X = counts(pool.text.tolist())
    document_freq = np.bincount(X.indices, minlength=X.shape[1])
    idf = (np.log((1. + len(pool)) / (1. + document_freq)) + 1).astype(np.float32)
    X = transform_counts(X, idf)
    with threadpool_limits(limits=2):
        model = LinearSVC(C=.8, class_weight="balanced", dual=True, random_state=42).fit(X, pool.model)
    assert np.array_equal(model.classes_, labels)
    scale = np.maximum(abs(model.coef_).max(1) / 127, 1e-9).astype(np.float32)
    state = {"sequence_q": np.rint(model.coef_ / scale[:, None]).clip(-127, 127).astype(np.int8),
             "sequence_scale": scale, "sequence_idf": idf, "sequence_bias": model.intercept_.astype(np.float32),
             "labels": labels}
    np.savez_compressed(args.out / "sequence.npz", **state)
    scores = sequence_scores(train.text.tolist(), state)
    np.savez_compressed(args.out / "sequence-official.npz", ids=train.id.to_numpy(dtype=str), logits=scores)
    info = {"rows": len(pool), "by_model": pool.model.value_counts().to_dict(),
            "by_source": pool.source_dataset.value_counts().to_dict(),
            "source": "crtproduction/name-that-llm-open-pool", "source_version": 19,
            "official_accuracy": float((labels[scores.argmax(1)] == train.model.values).mean())}
    (args.out / "sequence-training.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("External-only accuracy on official labelled rows:", info["official_accuracy"], flush=True)


if __name__ == "__main__":
    main()
