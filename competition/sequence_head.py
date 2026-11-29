"""A compact external-only authorship head. The same extractor runs on Kaggle."""
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, HashingVectorizer
from sklearn.preprocessing import normalize


TOKENS = re.compile(r"[A-Za-z]+(?:[’'][A-Za-z]+)?|\d+(?:\.\d+)?|[^\s\w]")
FUNCTION = ENGLISH_STOP_WORDS | {"yet", "rather", "perhaps", "just", "still", "too", "only",
                                "while", "each", "often", "instead", "once", "thus", "even"}
DIMENSIONS = 65536


def authorship_grams(text):
    """Keep sentence boundaries, typography, discourse words and morphological patterns."""
    tokens = TOKENS.findall(text)
    shapes = ["<START>"]
    for i, word in enumerate(tokens):
        low = word.lower()
        if not word[0].isalnum():
            shape = word
        elif word[0].isdigit():
            shape = "DIGIT"
        elif low in FUNCTION:
            shape = low
        else:
            size = str(min(5, len(word) // 3))
            shape = ("C" if word[0].isupper() else "w") + size
            suffix = next((s for s in ("ing", "tion", "ness", "ment", "ity", "ly", "ed", "ous", "ive")
                           if low.endswith(s)), "")
            if suffix:
                yield "aff=" + shapes[-1] + "/" + suffix
        shapes.append(shape)
        yield "w=" + low
        if i and (low in FUNCTION or not word[0].isalnum()):
            yield "join=" + tokens[i-1].lower() + "/" + low
        if i < 5:
            yield f"lead{i}=" + low
        if i >= len(tokens) - 5:
            yield f"tail{len(tokens)-i}=" + low
        if i == 0 or tokens[i-1] in (".", "!", "?", ";", ":", "—"):
            yield "after_stop=" + low
        if i and tokens[i-1] in (".", "!", "?") and i + 1 < len(tokens):
            yield "opening=" + low + "/" + tokens[i+1].lower()
    shapes.append("<END>")
    for width in (1, 2, 3, 4):
        for j in range(len(shapes) - width + 1):
            yield "sty=" + "/".join(shapes[j:j+width])


def counts(texts):
    return HashingVectorizer(analyzer=authorship_grams, alternate_sign=False, norm=None,
                             n_features=DIMENSIONS, dtype=np.float32).transform(texts)


def transform_counts(X, idf):
    X = X.tocsr(copy=True)
    X.data = (1.0 + np.log(X.data)) * idf[X.indices]
    return normalize(X, copy=False)


def sequence_scores(texts, state, batch_size=96):
    weights = state["sequence_q"].astype(np.float32) * state["sequence_scale"][:, None]
    predictions = []
    for i in range(0, len(texts), batch_size):
        X = transform_counts(counts(texts[i:i+batch_size]), state["sequence_idf"])
        predictions.append(X @ weights.T + state["sequence_bias"])
    return np.concatenate(predictions)
