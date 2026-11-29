"""Measure how a frozen Qwen3-4B base model predicts the tokens in a passage."""
import numpy as np


def summarize(values, pieces):
    """Summarize token likelihoods by position and by token type."""
    positions = np.arange(len(values))
    punct = np.array([bool(t.strip()) and not any(c.isalnum() for c in t) for t in pieces])
    starts = np.array([t.startswith((" ", "\n")) for t in pieces])
    windows = (positions < 16, positions >= max(0, len(values) - 16), punct, starts,
               ~starts & ~punct, (positions > 0) & (positions < len(values) // 2))
    stats = [values.mean(0), values.std(0), np.quantile(values, [.10, .50, .90], axis=0).ravel()]
    for mask in windows:
        stats.append(values[mask].mean(0) if mask.any() else values.mean(0))
    return np.concatenate(stats).astype(np.float32)


def likelihood_features(texts, model_dir, batch_size=6, progress=False):
    import time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.float16,
                                                attn_implementation="sdpa", local_files_only=True)
    model = model.eval().to("cuda")
    ids = tokenizer(list(texts), add_special_tokens=False, truncation=True, max_length=384)["input_ids"]
    eos = tokenizer.eos_token_id
    ids = [row if row else [eos] for row in ids]
    order = np.argsort([len(row) for row in ids], kind="stable")
    result = [None] * len(ids)
    token_text = {}
    activations = []

    def capture(module, inputs, output):
        activations.append(output[0] if isinstance(output, tuple) else output)

    hook = model.model.layers[len(model.model.layers) * 2 // 3 - 1].register_forward_hook(capture)
    start = time.monotonic()
    try:
        with torch.inference_mode():
            for begin in range(0, len(order), batch_size):
                group = order[begin:begin + batch_size]
                seqs = [ids[i] for i in group]
                lengths = np.array([len(row) for row in seqs])
                width = int(lengths.max())
                data = torch.full((len(group), width), eos, dtype=torch.long)
                targets = torch.full_like(data, eos)
                valid = torch.arange(width)[None, :] < torch.from_numpy(lengths)[:, None]
                for j, seq in enumerate(seqs):
                    data[j, :len(seq)] = torch.tensor([eos] + seq[:-1])
                    targets[j, :len(seq)] = torch.tensor(seq)
                mask = valid.to("cuda")
                final = model.model(input_ids=data.to("cuda"), attention_mask=mask.long(),
                                    use_cache=False).last_hidden_state[mask]
                early = model.model.norm(activations.pop()[mask])
                correct = targets.to("cuda")[mask]
                chunks = []
                for k in range(0, len(correct), 128):
                    target = correct[k:k + 128, None]
                    z = model.lm_head(final[k:k + 128]).float()
                    chosen = z.gather(1, target)
                    lp = z.log_softmax(1)
                    final_lp = lp.gather(1, target)
                    rank = (z > chosen).sum(1, keepdim=True)
                    entropy = -(lp.exp() * lp).sum(1, keepdim=True)
                    gap = z.max(1, keepdim=True).values - chosen
                    del z, lp
                    early_lp = model.lm_head(early[k:k + 128]).float().log_softmax(1).gather(1, target)
                    chunks.append(torch.cat([final_lp, entropy, final_lp + entropy, rank.float().log1p(),
                                             (rank == 0).float(), (rank < 5).float(), gap, early_lp,
                                             final_lp - early_lp], 1).cpu().numpy())
                values = np.concatenate(chunks)
                offset = 0
                for i, row in zip(group, seqs):
                    for token in set(row).difference(token_text):
                        token_text[token] = tokenizer.decode([token], clean_up_tokenization_spaces=False)
                    result[i] = summarize(values[offset:offset + len(row)], [token_text[t] for t in row])
                    offset += len(row)
                if progress and (begin // batch_size) % 25 == 0:
                    print(f"Qwen likelihood {min(begin + batch_size, len(order))}/{len(order)}"
                          f" in {time.monotonic() - start:.1f}s", flush=True)
    finally:
        hook.remove()
    return np.stack(result)


if __name__ == "__main__":
    import argparse
    import csv
    import io
    from pathlib import Path
    import zipfile

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=6)
    args = p.parse_args()
    with zipfile.ZipFile(args.official) as archive, archive.open("train.csv") as stream:
        frame = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
    x = likelihood_features([r["text"] for r in frame], args.model, args.batch_size, progress=True)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite Qwen features")
    np.savez_compressed(args.out, ids=np.array([r["id"] for r in frame]), features=x)
