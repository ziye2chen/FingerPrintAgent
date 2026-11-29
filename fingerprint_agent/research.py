"""Controlled experiments on development labels and precomputed tool outputs."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .controller import POLICIES, TOOLS, decide


CALL_PENALTY = 0.01
SCHEDULE = ("economy", "neighbors", "retrieve_first", "stronger", "verify", "deep", "balanced")


@dataclass
class Development:
    labels: list[str]
    truth: np.ndarray
    signals: dict[str, np.ndarray]

    def save(self, path):
        np.savez_compressed(path, labels=np.array(self.labels), truth=self.truth, **self.signals)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["labels"].tolist(), data["truth"], {k: data[k] for k in TOOLS})


def metrics(truth, predictions, calls, labels) -> dict:
    n = len(labels)
    matrix = np.bincount(np.asarray(truth) * n + predictions, minlength=n*n).reshape(n, n)
    tp = matrix.diagonal()
    actual, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    recall = tp / np.maximum(actual, 1)
    f1 = 2 * tp / np.maximum(actual + predicted, 1)
    return {"balanced_accuracy": float(recall.mean()), "macro_f1": float(f1.mean()),
            "per_class_recall": dict(zip(labels, recall.tolist())), "confusion": matrix.tolist(),
            "avg_calls": float(np.mean(calls)), "call_counts": dict(sorted(Counter(map(int, calls)).items())),
            "passages": int(actual.sum())}


def analyze_errors(result: dict, labels: list[str]) -> dict:
    confusion = np.array(result["confusion"])
    np.fill_diagonal(confusion, 0)
    pairs = sorted(((int(confusion[i, j]), labels[i], labels[j]) for i, j in zip(*np.nonzero(confusion))),
                   key=lambda row: (-row[0], row[1], row[2]))
    weakest = min(labels, key=result["per_class_recall"].get)
    return {"weakest": weakest, "weakest_recall": result["per_class_recall"][weakest],
            "confused_pairs": [{"actual": a, "predicted": p, "count": c} for c, a, p in pairs[:5]]}


def run_experiment(dev: Development, key: str):
    policy = POLICIES[key]
    predictions, costs = [], []
    for i in range(len(dev.truth)):
        scores, steps, _ = decide(lambda name: dev.signals[name][i], policy, 3)
        predictions.append(int(np.argmax(scores)))
        costs.append(len(steps))
    pred, calls = np.asarray(predictions), np.asarray(costs)
    summary = metrics(dev.truth, pred, calls, dev.labels)
    summary["objective"] = summary["balanced_accuracy"] - CALL_PENALTY * (summary["avg_calls"] - 1)
    diag = analyze_errors(summary, dev.labels)
    errors = pred != dev.truth
    strong_hit = dev.signals["strong"].argmax(axis=1) == dev.truth
    retrieval_hit = dev.signals["retrieval"].argmax(axis=1) == dev.truth
    diag.update({
        "errors": int(errors.sum()), "early_errors": int(np.count_nonzero(errors & (calls == 1))),
        "recoverable_by_strong": int(np.count_nonzero(errors & strong_hit)),
        "recoverable_by_retrieval": int(np.count_nonzero(errors & retrieval_hit)),
        "extra_calls_same_as_light": int(np.count_nonzero((calls > 1) & (pred == dev.signals["light"].argmax(1)))),
    })
    return summary, diag


def _proposals(diag, current: str):
    if diag["early_errors"] >= max(1, 0.10 * diag["errors"]):
        yield "verify", f"轻量分类器提前停止的样本中有 {diag['early_errors']} 篇误判，试验提高复核门槛。"
    if diag["recoverable_by_strong"] >= diag["recoverable_by_retrieval"]:
        yield "stronger", f"增强分类器能单独纠正当前的 {diag['recoverable_by_strong']} 篇误判，试验提高它的权重。"
        yield "deep", "试验扩大增强复核范围，观察额外调用能否换取更高的召回率。"
    else:
        yield "neighbors", f"独立检索投票能纠正 {diag['recoverable_by_retrieval']} 篇误判，试验增加其权重。"
        yield "retrieve_first", "试验让训练样本先提供线索，观察是否可以更早停止。"
    if diag["extra_calls_same_as_light"]:
        yield "economy", f"{diag['extra_calls_same_as_light']} 篇在追加工具后首选标签未变，试验减少调用。"
    for name in SCHEDULE:
        if name != current:
            yield name, f"根据剩余实验预算检验「{POLICIES[name].title}」。"


def compact(metrics_dict):
    return {key: metrics_dict[key] for key in ("balanced_accuracy", "macro_f1", "avg_calls", "objective")}


def research(dev: Development, start="balanced", strategy="guided", budget=3, planner=None):
    if start not in POLICIES or strategy not in ("guided", "fixed", "no_memory", "llm"):
        raise ValueError("未知的研究策略或起始配置。")
    if type(budget) is not int or not 1 <= budget <= len(POLICIES) - 1:
        raise ValueError(f"实验预算应为 1 至 {len(POLICIES)-1} 的整数。")
    if strategy == "llm" and planner is None:
        raise ValueError("此服务尚未配置语言模型规划器。")
    current = start
    best, diagnosis = run_experiment(dev, current)
    initial, initial_diag = compact(best), diagnosis
    attempted = {start}
    trials = []
    for _ in range(budget):
        unavailable = attempted if strategy != "no_memory" else {current}
        allowed = [name for name in SCHEDULE if name not in unavailable]
        if strategy == "fixed":
            candidate, reason = allowed[0], "按预先登记的固定顺序选择下一个实验。"
        elif strategy == "llm":
            candidate, reason = planner(diagnosis, current, compact(best), allowed, trials)
            if candidate not in allowed:
                raise ValueError("语言模型返回了候选集以外的配置。")
        else:
            candidate, reason = next((k, r) for k, r in _proposals(diagnosis, current) if k in allowed)
        attempted.add(candidate)
        result, updated_diag = run_experiment(dev, candidate)
        adopted = result["objective"] > best["objective"] + 1e-12
        trials.append({"index": len(trials) + 1, "from": current, "candidate": candidate,
                       "reason": reason, "adopted": adopted, "before": compact(best),
                       "after": compact(result), "diagnosis_before": diagnosis})
        if adopted:
            current, best, diagnosis = candidate, result, updated_diag
    return {"strategy": strategy, "start": start, "winner": current, "budget": budget,
            "initial": initial, "final": compact(best), "trials": trials,
            "initial_diagnosis": initial_diag, "final_diagnosis": diagnosis,
            "unique_trials": len({trial["candidate"] for trial in trials})}
