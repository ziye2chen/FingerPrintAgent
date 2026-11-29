"""Frozen Qwen representations of function tokens, punctuation and passage endings."""
import numpy as np


FUNCTION = set(("a an the and or but because so as for to at on in of with from while when where how why"
                " if that this these those it its their they we you i one was were is are can could would"
                " might should will not no yet like just even still rather only than then there here").split())


def activation_features(texts, model_dir, batch_size=8, progress=False, deadline=None):
    import time
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), torch_dtype=torch.float16,
                                      attn_implementation="sdpa", local_files_only=True).eval().to("cuda")
    all_ids = tok(list(texts), add_special_tokens=False, truncation=True, max_length=384)["input_ids"]
    all_ids = [ids or [tok.eos_token_id] for ids in all_ids]
    order = np.argsort([len(ids) for ids in all_ids], kind="stable")
    outputs = []
    def save(module, inputs, out):
        outputs.append(out[0] if isinstance(out, tuple) else out)
    hooks = [model.layers[int(len(model.layers) * pct) - 1].register_forward_hook(save)
             for pct in (.40, .75)]
    word_types = {}
    result = [None] * len(order)
    start = time.monotonic()
    try:
        with torch.inference_mode():
            for begin in range(0, len(order), batch_size):
                if deadline is not None and time.time() >= deadline:
                    break
                batch = order[begin:begin + batch_size]
                ids = [all_ids[i] for i in batch]
                n = len(ids)
                lengths = np.array([len(row) + 1 for row in ids])
                width = int(lengths.max())
                token_ids = np.full((n, width), tok.eos_token_id, dtype=np.int64)
                typ = np.zeros((n, width), dtype=np.int16)
                for j, row in enumerate(ids):
                    token_ids[j, 1:len(row) + 1] = row
                    for token in set(row).difference(word_types):
                        piece = tok.decode([token], clean_up_tokenization_spaces=False).strip().lower()
                        word_types[token] = (2 if piece and not any(c.isalnum() for c in piece)
                                             else 1 if piece in FUNCTION else 0)
                    typ[j, 1:len(row) + 1] = [word_types[t] for t in row]
                pos = np.arange(width)[None, :]
                mask = pos < lengths[:, None]
                content = mask & (pos > 0)
                tail = content & (pos >= lengths[:, None] - 16)
                def weights(m):
                    m = np.where(m.any(1)[:, None], m, content)
                    return torch.as_tensor(m / m.sum(1, keepdims=True), dtype=torch.float32, device="cuda")
                mix = torch.stack([weights(content), weights(typ == 1), weights(typ == 2), weights(tail)], 1)
                model(input_ids=torch.from_numpy(token_ids).to("cuda"),
                      attention_mask=torch.from_numpy(mask).long().to("cuda"), use_cache=False)
                blocks = []
                for level in outputs:
                    h = torch.nn.functional.normalize(level.float(), dim=2)
                    avg, fun, pn, end = (mix @ h).unbind(1)
                    for v in (avg, fun - avg, pn - avg, end - avg):
                        blocks.append(torch.nn.functional.normalize(v, dim=1))
                packed = torch.cat(blocks, 1).half().cpu().numpy()
                outputs.clear()
                for j, i in enumerate(batch):
                    result[i] = packed[j]
                if progress and begin % (batch_size * 125) == 0:
                    print(f"Qwen activations {min(begin + batch_size, len(order))}/{len(order)}"
                          f" in {time.monotonic()-start:.1f}s", flush=True)
    finally:
        for h in hooks:
            h.remove()
    width = 8 * model.config.hidden_size
    return np.stack([r if r is not None else np.full(width, np.nan, dtype=np.float16) for r in result])


if __name__ == "__main__":
    import argparse
    import csv
    from pathlib import Path
    import io
    import zipfile

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=12)
    args = p.parse_args()
    if args.input.suffix == ".zip":
        with zipfile.ZipFile(args.input) as archive, archive.open("train.csv") as stream:
            rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
    else:
        with args.input.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    x = activation_features([r["text"] for r in rows], args.model, args.batch_size, progress=True)
    assert np.isfinite(x).all()
    np.savez(args.out, ids=np.array([r["id"] for r in rows]), features=x)
