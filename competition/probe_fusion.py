"""Combine a frozen-stack decision with an independently trained activation probe."""
import numpy as np
from scipy.special import softmax

from reranker import typical_logits, typography_mask


def prepare(texts, labels, probability, original, protected, prior_strength):
    z = typical_logits(probability)
    allowed = typography_mask(texts, labels)
    permitted = np.array([not s.startswith("glm-") for s in labels])
    # Preserve the parent's likelihood and typography overrides, including GLM returns.
    mask = ~protected & permitted[original] & (np.argmax(z, axis=1) == original)
    z[~allowed] = -100.
    if prior_strength and len(z) >= 64:
        # Balanced accuracy gives every model equal weight. Shrink a batch-level prior adjustment.
        fixed = z.copy()
        bias = np.zeros(len(labels))
        for _ in range(12):
            marginal = softmax(1.8 * (fixed + bias), axis=1).mean(0)
            step = np.log(1. / (len(labels) * marginal.clip(1e-8)))
            bias += (step - step.mean()) / 1.8
        z += prior_strength * np.clip(bias, -.6, .6)
    permitted = allowed & permitted[None, :]
    gap_from_original = z[np.arange(len(original)), original, None] - z
    permitted &= gap_from_original <= 1.5
    mask &= permitted.sum(1) >= 2
    return z, permitted, mask


def apply_votes(original, base, permitted, eligible, scores, strength):
    out = original.copy()
    if not np.any(eligible):
        return out
    evidence = scores - scores.mean(1, keepdims=True)
    evidence /= np.maximum(evidence.std(1, keepdims=True), .05)
    alt = np.where(permitted[eligible], base[eligible] + strength * evidence[eligible], -np.inf)
    out[eligible] = alt.argmax(1)
    return out


def normalized_votes(official, external, external_share):
    def normalize(a):
        return (a - a.mean(1, keepdims=True)) / np.maximum(a.std(1, keepdims=True), .05)
    return (1 - external_share) * normalize(official) + external_share * normalize(external)
