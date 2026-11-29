"""Build a frozen-stack validation proxy and replay V62's actual final decision cell."""
import argparse
import base64
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import tempfile
import types
import zipfile

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from train_sequence import competition_train
from likelihood_queue import queue_order


V62_SHA = "a02398c7d6b5ddcf3c0c8946d9b8326b577de175cd685d69d770083aee69c3cd"
TRAIN_SHA = "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707"
SPLIT_SEED = 64117


def source_notebook(response_path):
    envelope = json.loads(response_path.read_text(encoding="utf-8"))
    source = envelope["blob"]["source"]
    if hashlib.sha256(source.encode()).hexdigest() != V62_SHA:
        raise ValueError("Expected the pinned, unmodified V62 source from Kaggle.")
    return json.loads(source), envelope["metadata"]


def cell(nb, i):
    return "".join(nb["cells"][i]["source"])


def split_prompts(frame):
    groups = frame.prompt_id.to_numpy()
    unique = np.unique(groups)
    hold_groups = np.random.default_rng(SPLIT_SEED).permutation(unique)[:30]
    audit = np.isin(groups, hold_groups)
    dev = np.flatnonzero(~audit)
    folds = np.full(len(frame), -1, dtype=int)
    for fold, (_, va) in enumerate(GroupKFold(5, shuffle=True, random_state=SPLIT_SEED)
                                   .split(dev, groups=groups[dev])):
        folds[dev[va]] = fold
    return folds


def public_base(root, train, labels, y, stack_share=.5):
    def load(pattern):
        matches = list(root.glob(pattern))
        if len(matches) != 1:
            raise ValueError(f"Expected one {pattern}, found {len(matches)}")
        return np.load(matches[0], allow_pickle=False)

    with load("*__diverse_oof.npz") as a:
        np.testing.assert_array_equal(a["ids"].astype(str), train.id)
        np.testing.assert_array_equal(a["labels"], labels)
        np.testing.assert_array_equal(a["y"], y)
        stack = a["nested"][-1].astype(float)
    parts = []
    for name in ("deberta", "modernbert", "svc"):
        with load(f"document-{name}*official.npz") as a:
            np.testing.assert_array_equal(a["labels"], labels)
            np.testing.assert_array_equal(a["y"], y)
            if "ids" in a:
                np.testing.assert_array_equal(a["ids"].astype(str), train.id)
            parts.append(log_softmax(.7 * a["logits"], axis=1))
    for name in ("q8", "wemm4"):
        manifest = json.loads(next(root.glob(f"ntl-native-{name}*__manifest.json")).read_text())
        np.testing.assert_array_equal(manifest["classes"], labels)
        assert manifest["official_rows"] == len(y)
        with load(f"ntl-native-{name}*__oof_reference.npz") as a:
            assert a["plain"].shape == a["centered"].shape == stack.shape
            parts.append(log_softmax(.55 * a["plain"] + .45 * a["centered"], axis=1))
    return log_softmax(stack_share * stack + (1 - stack_share) * np.mean(parts, axis=0), axis=1)


def reference_modules(nb):
    for i, name in [(7, "pngy_residual"), (29, "prefix_decisions")]:
        module = types.ModuleType(name)
        exec(compile(cell(nb, i).split("\n", 1)[1], name, "exec"), module.__dict__)
        sys.modules[name] = module
    # V62's likelihood functions are pure NumPy/pandas functions. The CLI comes after them.
    stage = types.ModuleType("prefix_variant")
    src = cell(nb, 26).split("\n", 1)[1].split("def main():", 1)[0]
    exec(compile(src, "V62_prefix_functions", "exec"), stage.__dict__)
    payload = re.search(r'V1_PAYLOAD = "([^"]+)"', cell(nb, 27)).group(1)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(payload)), mode="r:gz") as package:
        model = json.load(package.extractfile(next(n for n in package.getnames() if n.endswith("ll_model.json"))))
    return stage, model


def pb_features(archive, ids, stage):
    with zipfile.ZipFile(archive) as z:
        spec = json.loads(z.read("spec.json"))
        heads = {t: pd.read_csv(z.open(t + "_features.csv"), dtype={"id": str}).set_index("id")
                 for t in ("flash", "glm53")}
        paired = pd.read_parquet(z.open("paired_token_features.parquet"))
    for a in [paired, *heads.values()]:
        assert a.index.is_unique and set(a.index) == set(ids)
    return np.column_stack([stage.build_54_matrix(heads, ids, spec["features_54"], spec["diff_features"]),
                            paired.loc[ids, spec["features_61"]].to_numpy(dtype=float)])


def pb_predict(x, y, fit, test):
    scale = StandardScaler().fit(x[fit])
    xt, xv = scale.transform(x[fit]), scale.transform(x[test])
    pred = .55 * LogisticRegression(C=.025, max_iter=1000).fit(xt, y[fit]).predict_proba(xv)
    for seed in (42, 1042, 2042):
        head = lgb.LGBMClassifier(objective="multiclass", num_class=18, n_estimators=220,
                                  learning_rate=.03, num_leaves=15, min_child_samples=25,
                                  subsample=.8, colsample_bytree=.7, reg_alpha=1., reg_lambda=5.,
                                  random_state=seed, verbose=-1, n_jobs=4)
        pred += (.45 / 3) * head.fit(xt, y[fit]).predict_proba(xv)
    return np.log(np.clip(pred, 1e-8, 1.))


def after_prefix(z, ll, labels, stage, model, alpha=0., coverage=.4, texts=None):
    order = queue_order(z, labels, alpha)
    limit = int(coverage * len(z))
    if alpha and texts is not None:
        lengths = np.array([len(t) for t in texts])
        price = np.minimum(lengths * model.get("tok_per_char", .235) * 1.05,
                           model["max_text_tokens"]) + model.get("prefix_rows", 13)
        budget = price[queue_order(z, labels, 0.)[:limit]].sum()
        limit = min(limit, np.searchsorted(np.cumsum(price[order]), budget + 1e-7, side="right"))
    sel = order[:limit]
    delta, cal = stage.compute_hybrid_delta(z, ll[sel], labels, model["W"], model["entropy_ref"],
                                            hybrid_alpha=.5)
    ramp = np.clip((np.arange(len(sel)) / len(z) - .30) / .10, 0., 1.)
    delta += .10 * ramp[:, None] * (cal["w3"] * stage.marginal_logodds(ll[sel], labels)
                                    - cal["w18"] * ll[sel])
    post = z.copy()
    post[sel] += delta
    return post, np.isin(np.arange(len(z)), sel)


def replay(nb, train, query, labels, z, post, selected, work):
    """Run the unmodified decision code with local paths and held-out predictions."""
    work = Path(work)
    train.to_csv(work / "train.csv", index=False)
    query.to_csv(work / "test.csv", index=False)
    np.savez(work / "stack.npz", logits=z, labels=labels, ids=query.id.to_numpy(dtype=str))
    vote_path = work / "prefix-votes.npz"
    np.savez(vote_path, logits=post, labels=labels, ids=query.id.to_numpy(dtype=str), sel_mask=selected)
    (work / "report.json").write_text('{"status":"applied"}')
    output = work / "proxy.parquet"
    pd.DataFrame({"id": query.id.to_list(), "model": np.array(labels)[post.argmax(1)]}).to_parquet(output)
    env = dict(FAST_COMMIT=False, OUT=str(output), DATA=str(work), V1_OUT=work, pd=pd, np=np,
               V1_TEST_CSV=str(work / "test.csv"), FINAL_LOGITS=str(work / "stack.npz"), os=os, json=json)
    src = cell(nb, 30).replace("'/kaggle/temp/prefix-votes.npz'", repr(str(vote_path)))
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, "V62_final_decisions", "exec"), env)
    saved = pd.read_parquet(output)
    np.testing.assert_array_equal(saved.id, query.id)
    return env["P_final"], np.searchsorted(labels, saved.model), env["_v1_glm_mask"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    args = p.parse_args()
    root = args.assets
    with zipfile.ZipFile(args.official) as z:
        assert hashlib.sha256(z.read("train.csv")).hexdigest() == TRAIN_SHA
    train = competition_train(args.official)
    assert train.id.is_unique and train.prompt_id.nunique() == 150
    labels = sorted(train.model.unique())
    y = np.searchsorted(labels, train.model)
    nb, _ = source_notebook(root / "reference-v62-response.json")
    stage, model = reference_modules(nb)
    z = public_base(root / "calibration", train, labels, y)
    x = pb_features(root / "pb115.zip", train.id.tolist(), stage)
    folds = split_prompts(train)
    prob, original, protected = np.empty_like(z), np.zeros(len(y), int), np.zeros(len(y), bool)
    all_ll = np.empty_like(z)
    with tempfile.TemporaryDirectory(dir=root) as work, threadpool_limits(limits=2, user_api="blas"):
        for k in [0, 1, 2, 3, 4, -1]:
            fit = (folds >= 0) & (folds != k)
            test = folds == k
            assert not set(train.prompt_id[fit]) & set(train.prompt_id[test])
            print(f"Fitting likelihood experts for fold {k} ({sum(test)} rows)", flush=True)
            cache = root / "trained" / f"pb115-seed{SPLIT_SEED}-fold{k}.npz"
            ids = train.id[test].to_numpy(dtype=str)
            if cache.exists():
                with np.load(cache, allow_pickle=False) as checkpoint:
                    np.testing.assert_array_equal(checkpoint["ids"], ids)
                    ll = checkpoint["ll"]
            else:
                ll = pb_predict(x, y, fit, test)
                np.savez_compressed(cache, ids=ids, ll=ll)
            all_ll[test] = ll
            post, selected = after_prefix(z[test], ll, labels, stage, model)
            prob[test], original[test], protected[test] = replay(
                nb, train[fit], train[test], labels, z[test], post, selected, work)
    np.savez_compressed(root / "trained" / "proxy.npz", ids=train.id.to_numpy(dtype=str), labels=labels,
                        probability=prob, original=original, protected=protected, folds=folds,
                        stack=z, pb_log_probability=all_ll)
    print("Saved validation proxy", flush=True)


if __name__ == "__main__":
    main()
