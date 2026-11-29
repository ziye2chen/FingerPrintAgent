"""Bounded research planning, with only aggregate validation diagnostics as input."""
import json
from urllib.request import Request, urlopen


EXPERIMENTS = {
    "balanced": "balance classifier and retrieval evidence",
    "economy": "stop earlier to reduce extra tool calls",
    "verify": "raise the exit margin to verify ambiguous texts more often",
    "stronger": "give the stronger classifier more voting weight",
    "neighbors": "give the nearest-neighbor retrieval vote more weight",
    "retrieve_first": "retrieve neighbors before invoking the stronger classifier",
    "deep": "send nearly all but the clearest decisions to the stronger classifier",
}


def planning_prompt(diagnosis, current, metrics, allowed, trials):
    options = "\n".join(f"{chr(65+i)}. {name}: {EXPERIMENTS[name]}" for i, name in enumerate(allowed))
    memory = [{"experiment": t["candidate"], "adopted": t["adopted"],
               "validation_objective": round(t["after"]["objective"], 4)} for t in trials]
    return (
        "Choose the next experiment for closed-set language model attribution. Maximize validation "
        "balanced accuracy minus 0.01 for every additional tool call per passage. Examine the error "
        "counts, tool-specific correctable errors and previous outcomes. Pick exactly one option.\n"
        f"Current policy: {current}\nValidation metrics: {json.dumps(metrics)}\n"
        f"Error diagnostics: {json.dumps(diagnosis)}\nPrevious trials: {json.dumps(memory)}\n"
        f"Available options:\n{options}\nAnswer with the option letter only."
    )


class EndpointPlanner:
    """An explicitly configured OpenAI-compatible chat endpoint. No passage text is sent."""

    def __init__(self, url: str, model: str):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = model

    def __call__(self, diagnosis, current, metrics, allowed, trials):
        prompt = planning_prompt(diagnosis, current, metrics, allowed, trials)
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "temperature": 0, "max_tokens": 8}
        request = Request(self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=30) as response:
                letter = json.load(response)["choices"][0]["message"]["content"].strip().rstrip(".").upper()
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise ValueError("规划服务没有返回可用的选择。请检查端点及模型名。") from exc
        alphabet = [chr(65 + i) for i in range(len(allowed))]
        if letter not in alphabet:
            raise ValueError("规划器未返回有效选项，本轮没有采用任何更改。")
        return allowed[alphabet.index(letter)], f"{self.model} 根据本轮验证错误与实验记录选择了选项 {letter}。"
