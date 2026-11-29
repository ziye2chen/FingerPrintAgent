"""A regularized correction to a frozen classifier, with its likelihood scores as offsets."""
import re
from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


FAMILIES = ("claude", "gemini", "gpt")
WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
MARKS = (",", ".", ";", ":", "!", "?", "—", " — ", "–", "-", "'", "’", '"', "“", "”",
         "(", ")", "/", "[", "*", "\n", "\n\n", "  ", "...", "…")
WORDS = ("a an the and or but yet so as for to at on in of with from while when where how why"
         " if that this these those it its their they we you i he she one be is are was were can"
         " could would might should will not no like just even still rather instead however"
         " often usually sometimes because than then there here perhaps almost only each").split()


def surface_features(texts):
    rows = []
    for text in texts:
        words = WORD.findall(text)
        n = max(len(words), 1)
        counts = Counter(w.lower() for w in words)
        wl = np.array([len(w) for w in words] or [0])
        sentences = [len(WORD.findall(s)) for s in re.split(r'(?<=[.!?])\s+', text)]
        size = max(len(text), 1)
        rows.append([np.log1p(n), np.log1p(size), len(counts) / n, wl.mean(), wl.std(),
                     np.mean(wl <= 3), np.mean(wl >= 8), np.log1p(len(sentences)),
                     np.mean(sentences), np.std(sentences), sentences[0], sentences[-1],
                     sum(c.isdigit() for c in text) / size, sum(c.isupper() for c in text) / size]
                    + [np.log1p(text.count(mark) * 100 / n) for mark in MARKS]
                    + [np.sqrt(counts[w] * 100 / n) for w in WORDS])
    return np.asarray(rows, dtype=np.float64)


def typical_logits(log_prob):
    # The parent and the calibration stack have different logit temperatures.
    z = np.log(np.maximum(np.asarray(log_prob, dtype=np.float64), 1e-14))
    ordered = np.sort(z, axis=1)
    unit = np.clip((ordered[:, -1] - ordered[:, -6]) / 3., .4, 4.)
    return (z - ordered[:, -1, None]) / unit[:, None]


def family_columns(labels):
    return [np.flatnonzero([s.startswith(f + "-") for s in labels]) for f in FAMILIES]


def fit_offsets(features, probability, target, labels, penalty):
    """Fit each family's conditional log odds, keeping the parent's coefficient fixed at one."""
    z = typical_logits(probability)
    states = {}
    for f, cols in zip(FAMILIES, family_columns(labels)):
        keep = np.isin(target, cols)
        x = np.asarray(features[keep], dtype=np.float64)
        mean = x.mean(0)
        scale = np.maximum(x.std(0), .025)
        x = np.column_stack([np.clip((x - mean) / scale, -4, 4), np.ones(len(x))])
        y = np.searchsorted(cols, target[keep])
        base = z[keep][:, cols]
        indicator = np.eye(len(cols))[y]
        shape = (x.shape[1], len(cols))

        def objective(w):
            w = w.reshape(shape)
            scores = base + x @ w
            lp = scores - logsumexp(scores, axis=1, keepdims=True)
            loss = -lp[np.arange(len(y)), y].sum() + .5 * penalty * (w * w).sum()
            return loss, (x.T @ (np.exp(lp) - indicator) + penalty * w).ravel()

        opt = minimize(objective, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B",
                       options={"maxiter": 160, "ftol": 1e-9})
        if not opt.success:
            raise RuntimeError(f"{f} optimizer: {opt.message}")
        states[f + "_mean"], states[f + "_scale"] = mean, scale
        states[f + "_coef"] = opt.x.reshape(shape)
    return states


def typography_mask(texts, labels):
    labels = np.asarray(labels)
    allowed = np.ones((len(texts), len(labels)), dtype=bool)
    spaced_allowed = np.isin(labels, ["claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"])
    for i, s in enumerate(texts):
        if " — " in s:
            allowed[i] &= spaced_allowed
        if "—" in s:
            allowed[i] &= np.array([not l.startswith("gemini-") for l in labels])
        if any(c in s for c in "’‘“”"):
            allowed[i] &= np.array([not l.startswith(("claude-", "glm-")) for l in labels])
    return allowed


def routes(texts, labels, probability, incumbent, protected):
    """Only revisit an unprotected parent winner with a plausible sibling."""
    z = typical_logits(probability)
    allowed = typography_mask(texts, labels)
    eligible = np.zeros(len(z), dtype=bool)
    for cols in family_columns(labels):
        scores = np.where(allowed[:, cols], z[:, cols], -np.inf)
        runner = np.sort(scores, axis=1)[:, -2]
        eligible |= np.isin(incumbent, cols) & (runner >= -1.5)
    eligible &= ~np.asarray(protected, dtype=bool) & (z.argmax(1) == incumbent)
    return z, allowed, eligible


def rerank(features, labels, z, allowed, incumbent, eligible, state, strength):
    result = np.array(incumbent, dtype=np.int64, copy=True)
    for f, cols in zip(FAMILIES, family_columns(labels)):
        sel = np.flatnonzero(eligible & np.isin(result, cols))
        if not len(sel):
            continue
        standardized = np.clip((features[sel] - state[f + "_mean"]) / state[f + "_scale"], -4, 4)
        coef = state[f + "_coef"]
        delta = standardized @ coef[:-1] + coef[-1]
        delta -= delta.mean(1, keepdims=True)
        prior = z[sel][:, cols]
        scores = prior + strength * np.clip(delta, -2.5, 2.5)
        scores[~allowed[sel][:, cols] | (prior < -1.5)] = -np.inf
        result[sel] = cols[scores.argmax(1)]
    return result
