"""One bounded tool loop used both for live inference and validation replay."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class Policy:
    key: str
    title: str
    description: str
    first_gap: float
    next_gap: float
    weights: tuple[float, float, float]  # light, strong, retrieval
    first_extra: str = "strong"


PROFILES = [
    Policy("balanced", "均衡策略", "兼顾分类与检索证据", .045, .14, (.25, .62, .13)),
    Policy("economy", "优先节省调用", "降低提前停止所需的分差", .022, .08, (.25, .62, .13)),
    Policy("verify", "核验接近的预测", "提高分差门槛，让更多段落进入复核", .095, .22, (.25, .62, .13)),
    Policy("stronger", "提高增强模型权重", "优先采用字符与文体分类信号", .085, .13, (.12, .83, .05)),
    Policy("neighbors", "提高检索权重", "让邻近训练样本在融合中占更大权重", .060, .19, (.18, .52, .30)),
    Policy("retrieve_first", "先检索再分类", "先查相似段落，再决定是否调用增强模型",
           .065, .10, (.20, .66, .14), "retrieval"),
    Policy("deep", "扩大增强复核范围", "除高分差段落外均调用增强分类器", .15, .10, (.10, .85, .05)),
]
POLICIES = {p.key: p for p in PROFILES}
TOOLS = ("light", "strong", "retrieval")
VARIANTS = ("adaptive", "fixed", "light", "strong", "no_retrieval", "no_strong")
MAX_TEXT = 16000


def validate_request(text, budget, variant="adaptive"):
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
        raise ValueError(f"请输入 1 至 {MAX_TEXT} 个字符的段落。")
    if type(budget) is not int or not 1 <= budget <= 3:
        raise ValueError("工具预算应为 1 至 3 的整数。")
    if variant not in VARIANTS:
        raise ValueError("未知的归因模式。")


def _sequence(policy, variant):
    if variant in ("light", "strong"):
        return (variant,)
    if variant == "no_retrieval":
        return ("light", "strong")
    if variant == "no_strong":
        return ("light", "retrieval")
    tail = ("strong", "retrieval") if policy.first_extra == "strong" else ("retrieval", "strong")
    return ("light", *tail)


def decide(call, policy: Policy, budget: int, variant: str = "adaptive"):
    """call(tool) returns a class-score vector. A skipped tool is never executed."""
    sequence = _sequence(policy, variant)
    trace, weighted, total_weight = [], None, 0
    for step, tool in enumerate(sequence):
        start = perf_counter()
        signal = call(tool)
        weight = policy.weights[TOOLS.index(tool)]
        weighted = weight * signal if weighted is None else weighted + weight * signal
        total_weight += weight
        fused = weighted / total_weight
        top = int(np.argmax(fused))
        ordered = np.partition(fused, -2)[-2:]
        margin = float(ordered[-1] - ordered[-2])
        threshold = policy.first_gap if step == 0 else policy.next_gap
        trace.append({"tool": tool, "leader_index": top, "score": float(fused[top]),
                      "margin": margin, "threshold": threshold,
                      "ms": round((perf_counter() - start) * 1000, 3)})
        if step + 1 == len(sequence):
            reason = "all_tools" if len(sequence) > 1 else "single_tool"
            break
        if variant != "fixed" and margin >= threshold:
            reason = "margin"
            break
        if step + 1 >= budget:
            reason = "budget"
            break
    return fused, trace, reason


def attribute(tools, text: str, policy: Policy, budget=3, variant="adaptive"):
    from .models import writing_features

    validate_request(text, budget, variant)
    start = perf_counter()
    text = text.strip()
    evidence = []

    def call(name):
        nonlocal evidence
        if name == "retrieval":
            scores, evidence = tools.retrieve(text)
            return scores
        return tools.predict(text, name)

    scores, trace, reason = decide(call, policy, budget, variant)
    for step in trace:
        step["leader"] = tools.labels[step.pop("leader_index")]
    ranking = [{"model": tools.labels[i], "score": float(scores[i])}
               for i in np.argsort(-scores, kind="stable")]
    features = writing_features(text)[1]
    return {"model": ranking[0]["model"], "ranking": ranking, "trace": trace, "stop": reason,
            "calls": len(trace), "budget": budget, "policy": policy.key, "variant": variant,
            "elapsed_ms": round((perf_counter() - start) * 1000, 3),
            "fingerprint": features, "evidence": evidence}
