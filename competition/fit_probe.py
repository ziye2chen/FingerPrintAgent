"""Fit linear probes on balanced prompt panels and independent external model-labelled text."""
import argparse
import csv
import io
from pathlib import Path
import zipfile

import numpy as np
import torch


def solve_probe(x, labels, n_classes, groups=None):
    """Ridge regression in a metric which attenuates directions shared by a prompt's answers."""
    mean = x.mean(0)
    xc = x - mean
    design = torch.nn.functional.one_hot(labels, n_classes).float()
    intercept = design.mean(0)
    design -= intercept
    kernel = xc @ xc.T
    prompt_avg = None
    if groups is not None:
        idx = np.unique(groups, return_inverse=True)[1]
        pool = torch.nn.functional.one_hot(torch.tensor(idx, device=x.device)).T.float()
        pool /= pool.sum(1, keepdim=True)
        prompt_avg = pool @ xc
        cross = xc @ prompt_avg.T
        cov = prompt_avg @ prompt_avg.T
        cov.diagonal().add_(.08)
        basis = torch.linalg.solve(cov, cross.T)
        kernel -= .80 * (cross @ basis)
    kernel.diagonal().add_(.70 if groups is not None else 3.)
    dual = torch.cholesky_solve(design, torch.linalg.cholesky(kernel))
    w = xc.T @ dual
    if prompt_avg is not None:
        w -= .80 * prompt_avg.T @ (basis @ dual)
    b = intercept - mean @ w
    scale = (w.abs().amax(0) / 127).clamp_min(1e-10)
    return {"q": torch.round(w / scale).clamp(-127, 127).to(torch.int8).cpu().numpy(),
            "scale": scale.cpu().numpy(), "bias": b.cpu().numpy()}


def evaluate(x, state):
    w = torch.as_tensor(state["q"], device=x.device).float()
    scale = torch.as_tensor(state["scale"], device=x.device)
    bias = torch.as_tensor(state["bias"], device=x.device)
    return ((x @ w) * scale + bias).cpu().numpy()


def activations(path, ids):
    with np.load(path, allow_pickle=False) as a:
        np.testing.assert_array_equal(a["ids"], ids)
        return torch.as_tensor(a["features"], device="cuda").float()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", type=Path, required=True)
    p.add_argument("--trained", type=Path, required=True)
    args = p.parse_args()
    out = args.trained
    with zipfile.ZipFile(args.official) as a, a.open("train.csv") as f:
        rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))
    ids = [r["id"] for r in rows]
    labels = np.array(sorted({r["model"] for r in rows}))
    y = torch.tensor(np.searchsorted(labels, [r["model"] for r in rows]), device="cuda")
    groups = np.array([r["prompt_id"] for r in rows])
    with np.load(out / "proxy.npz", allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref["ids"], ids)
        folds = ref["folds"]
    x = activations(out / "probe-official.npz", ids)
    off = np.zeros((len(x), len(labels)), dtype=np.float32)
    with torch.inference_mode():
        for fold in [0, 1, 2, 3, 4, -1]:
            fit, va = (folds >= 0) & (folds != fold), folds == fold
            assert not set(groups[fit]) & set(groups[va])
            model = solve_probe(x[fit], y[fit], len(labels), groups[fit])
            off[va] = evaluate(x[va], model)
            if fold == -1:
                audit_state = model
        final = solve_probe(x, y, len(labels), groups)
        with (out / "probe-corpus.csv").open(encoding="utf-8", newline="") as f:
            ext_docs = list(csv.DictReader(f))
        ext = activations(out / "probe-external.npz", [r["id"] for r in ext_docs])
        ye = torch.tensor(np.searchsorted(labels, [r["model"] for r in ext_docs]), device=x.device)
        print(f"Fitting ridge on {len(ext)} external documents and {ext.shape[1]} features", flush=True)
        anchor = solve_probe(ext, ye, len(labels))
        outside = evaluate(x, anchor)
    np.savez_compressed(out / "probe-scores.npz", ids=ids, official=off, external=outside)
    weights = {f"{name}_{k}": v for name, st in [("official", final), ("external", anchor)]
               for k, v in st.items()}
    np.savez_compressed(out / "probe-weights.npz", labels=labels, **weights)
    weights.update({f"official_{k}": v for k, v in audit_state.items()})
    np.savez_compressed(out / "probe-audit-weights.npz", labels=labels, **weights)
    print("Saved out-of-fold logits and deployment weights", flush=True)


if __name__ == "__main__":
    main()
