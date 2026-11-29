"""Deployment entry point for the new stage, shared by Kaggle and the local replay."""
import time

import numpy as np

from activation_probe import activation_features
from probe_fusion import apply_votes, normalized_votes, prepare


def predict_documents(texts, labels, probability, original, protected, config, weights=None,
                      model_dir=None, deadline=None, verify_gpu=False, extractor=activation_features):
    original = np.asarray(original, dtype=int)
    if probability.shape != (len(texts), len(labels)) or len(original) != len(texts):
        raise ValueError("The ensemble probabilities, labels and passages must be aligned.")
    if not len(original):
        return original.copy(), {"rows": 0, "eligible": 0, "gpu_rows": 0, "changed": 0}
    if not np.isfinite(probability).all() or (probability < 0).any():
        raise ValueError("Invalid ensemble probabilities.")
    z, permitted, eligible = prepare(texts, labels, probability, original, np.asarray(protected, dtype=bool),
                                     config["prior_strength"])
    evidence = np.zeros_like(z)
    final = apply_votes(original, z, permitted, eligible, evidence, 0.)
    gpu_rows = 0
    sel = np.arange(len(texts)) if verify_gpu else np.flatnonzero(eligible)
    time_left = deadline is None or time.time() < deadline - 70
    if config["probe_strength"] and len(sel) and time_left:
        np.testing.assert_array_equal(weights["labels"], labels)
        feats = extractor([texts[i] for i in sel], model_dir(), batch_size=8, deadline=deadline)
        ready = np.isfinite(feats).all(1)
        done = sel[ready]
        if len(done):
            x = feats[ready].astype(np.float32)
            def head(name):
                return ((x @ weights[name + "_q"].astype(np.float32)) * weights[name + "_scale"]
                        + weights[name + "_bias"])
            share = config["external_share"]
            official = head("official") if share < 1. else None
            external = head("external") if share > 0. else official
            evidence[done] = normalized_votes(external if official is None else official, external, share)
            take = eligible & np.isin(np.arange(len(texts)), done)
            refined = apply_votes(original, z, permitted, take, evidence, config["probe_strength"])
            final[take] = refined[take]
            gpu_rows = len(done)
    return final, {"rows": len(texts), "eligible": int(eligible.sum()), "gpu_rows": gpu_rows,
                   "changed": int((final != original).sum()), "time_available": bool(time_left)}
