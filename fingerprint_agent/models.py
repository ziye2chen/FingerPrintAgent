"""Train-only classifiers, writing features and an inspectable reference index."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
from scipy import sparse
from scipy.special import softmax
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC

from .data import Passage


WORDS = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|\d+(?:\.\d+)?")
TOKENS = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|\d+|[^\w\s]")
SENTENCES = re.compile(r"(?<=[.!?])(?:[”’\"']*)\s+")
PUNCT = (",", ".", ":", ";", "!", "?", "—", "–", "-", "(", ")", '"', "“", "’", "'", "/", "*", "\n")
FUNCTION = ("a", "the", "of", "in", "to", "and", "but", "or", "with", "that", "as", "is",
            "it", "this", "rather", "which", "yet", "so", "because", "when", "one", "not",
            "for", "you", "they", "their", "than", "while", "then", "only", "by", "from")
STYLE_WORDS = ENGLISH_STOP_WORDS.union(FUNCTION, {"does", "did", "like", "just", "really", "very"})


def style_view(text: str) -> str:
    """Keep function words, punctuation and coarse word shapes, discarding topics."""
    result = []
    for token in TOKENS.findall(text):
        lower = token.lower()
        if lower in STYLE_WORDS or not token[0].isalnum():
            result.append(lower)
        elif token[0].isdigit():
            result.append("NUM")
        else:
            shape = "Cap" if token[0].isupper() else "w"
            result.append(shape + str(min(4, len(token) // 3)))
    return " ".join(result)


def writing_features(text: str) -> tuple[list[float], dict]:
    words = WORDS.findall(text)
    count = len(words)
    denom = max(count, 1)
    lengths = [len(w) for w in words] or [0]
    sentences = [s for s in SENTENCES.split(text.strip()) if s]
    sentence_lengths = [len(WORDS.findall(s)) for s in sentences] or [0]
    frequency = Counter(w.lower() for w in words)
    chars = Counter(text)
    unique = len(frequency) / denom
    values = [
        np.log1p(count), np.mean(lengths), np.std(lengths), max(lengths),
        unique, sum(n == 1 for n in frequency.values()) / denom,
        sum(n >= 8 for n in lengths) / denom, sum(n <= 3 for n in lengths) / denom,
        sum(w.isupper() for w in words) / denom, sum(w.isdigit() for w in words) / denom,
        len(sentences), np.mean(sentence_lengths), np.std(sentence_lengths), max(sentence_lengths),
        len(text) / denom,
    ]
    values.extend(chars[c] * 100 / denom for c in PUNCT)
    values.extend(frequency[w] * 100 / denom for w in FUNCTION)
    return values, {"words": count, "sentences": len(sentences), "unique_ratio": round(unique, 3),
                    "em_dashes": chars["—"], "commas": chars[","]}


def _style_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                           ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           max_features=14000, dtype=np.float32)


class FingerprintTools:
    """All tools share a sorted class order. Retrieval contains official training rows only."""

    def fit(self, train: list[Passage], support: list[Passage]) -> FingerprintTools:
        self.references = train
        texts = [r.text for r in train]
        targets = [r.model for r in train]
        self.lexical = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                      max_features=35000, strip_accents="unicode", dtype=np.float32)
        self.light = LinearSVC(C=1.0, class_weight="balanced", dual=True, random_state=37)
        self.light.fit(self.lexical.fit_transform(texts), targets)
        self.labels = list(self.light.classes_)

        # Fit the index on official training prompts before adding any external examples.
        self.ref_style = _style_vectorizer()
        self.ref_grams = self.ref_style.fit_transform([style_view(t) for t in texts])
        features = np.asarray([writing_features(t)[0] for t in texts], dtype=np.float32)
        self.ref_scaler = StandardScaler().fit(features)
        self.ref_numbers = self._scaled(features, self.ref_scaler)
        self.ref_classes = np.array([self.labels.index(y) for y in targets])

        joined = train + support
        joined_text = [r.text for r in joined]
        self.characters = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3,
                                          max_features=48000, sublinear_tf=True, lowercase=False,
                                          dtype=np.float32)
        self.structural = _style_vectorizer()
        self.strong_scaler = StandardScaler()
        matrix = self._strong_matrix(joined_text, fit=True)
        sample_weight = np.array([1.0] * len(train) + [0.55] * len(support))
        self.strong = LinearSVC(C=1.4, class_weight="balanced", dual=True, random_state=37)
        self.strong.fit(matrix, [r.model for r in joined], sample_weight=sample_weight)
        if list(self.strong.classes_) != self.labels:
            raise ValueError("The classifiers must share one closed candidate set.")
        return self

    @staticmethod
    def _scaled(matrix, scaler):
        return normalize(np.clip(scaler.transform(matrix), -5, 5))

    def _strong_matrix(self, texts: list[str], fit=False):
        views = [style_view(t) for t in texts]
        numbers = np.asarray([writing_features(t)[0] for t in texts], dtype=np.float32)
        if fit:
            characters = self.characters.fit_transform(texts)
            structural = self.structural.fit_transform(views)
            self.strong_scaler.fit(numbers)
        else:
            characters = self.characters.transform(texts)
            structural = self.structural.transform(views)
        scaled = self._scaled(numbers, self.strong_scaler)
        return sparse.hstack((characters, structural * 0.80, sparse.csr_matrix(scaled * 0.65)),
                             format="csr")

    def predict_many(self, texts: list[str], model_type: str) -> np.ndarray:
        if model_type == "light":
            raw = self.light.decision_function(self.lexical.transform(texts))
        elif model_type == "strong":
            raw = self.strong.decision_function(self._strong_matrix(texts))
        else:
            raise ValueError("model_type must be light or strong.")
        if raw.ndim == 1:
            raw = np.column_stack((-raw, raw))
        # A common score scale for fusion. These scores are not calibrated probabilities.
        return softmax(3.0 * raw, axis=1)

    def predict(self, text: str, model_type: str) -> np.ndarray:
        return self.predict_many([text], model_type)[0]

    def retrieve(self, text: str, k: int = 7) -> tuple[np.ndarray, list[dict]]:
        if k < 1:
            raise ValueError("k must be positive.")
        grams = self.ref_style.transform([style_view(text)])
        gram_sim = (self.ref_grams @ grams.T).toarray().ravel()
        numbers = np.asarray([writing_features(text)[0]], dtype=np.float32)
        numeric_sim = (self.ref_numbers @ self._scaled(numbers, self.ref_scaler).T).ravel()
        similarity = np.clip(0.65 * gram_sim + 0.35 * numeric_sim, 0, 1)
        # The reference rows are ID-sorted, making equal scores deterministic.
        best = np.argsort(-similarity, kind="stable")[:k]
        votes = np.full(len(self.labels), 0.08)
        np.add.at(votes, self.ref_classes[best], np.maximum(similarity[best], 0.001) ** 2)
        evidence = []
        for index in best:
            ref = self.references[index]
            evidence.append({"id": ref.id, "prompt_id": ref.prompt_id, "model": ref.model,
                             "similarity": round(float(similarity[index]), 4),
                             "text": ref.text})
        return votes / votes.sum(), evidence
