"""Run a real constrained-choice language-model planner on the development cache."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fingerprint_agent.planner import planning_prompt
from fingerprint_agent.research import Development, research


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--model", required=True, help="Local Transformers model directory or model ID")
    parser.add_argument("--model-name", required=True, help="Public model identifier for the report")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    manifest = json.loads((args.release / "manifest.json").read_text(encoding="utf-8"))
    dev = Development.load(args.release / "development.npz")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, local_files_only=True)
    model.to(device).eval()

    def choose(diagnosis, current, metrics, allowed, trials):
        prompt = planning_prompt(diagnosis, current, metrics, allowed, trials) + "\nAnswer: "
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        letters = [chr(65 + i) for i in range(len(allowed))]
        ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in letters]
        if any(len(seq) != 1 for seq in ids):
            raise ValueError("This tokenizer must encode each uppercase option letter as one token.")
        with torch.inference_mode():
            logits = model(**inputs).logits[0, -1, [seq[0] for seq in ids]]
            index = int(torch.argmax(logits).item())
        return allowed[index], f"{args.model_name} 根据验证摘要，在有效选项中选择了 {letters[index]}。"

    run = research(dev, strategy="llm", budget=manifest["research_budget"], planner=choose)
    run.update({"release": manifest["release"], "planner_model": args.model_name,
                "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
                "slurm_job": os.environ.get("SLURM_JOB_ID")})
    args.out.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Winner {run['winner']}, development BA {run['final']['balanced_accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
