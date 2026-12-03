"""Resolve the files consumed by the competition notebook in either Kaggle mount layout."""
import json
import os
from pathlib import Path
import tempfile


def source_roots(root, layout, ref):
    return root / layout / ref, root / ref.rsplit("/", 1)[-1]


def resolve_segments(root, groups):
    expected = {f["name"]: f["bytes"] for g in groups.values() for f in g["files"]}
    paths, failures = {}, {}

    def inspect(path):
        name = path.name
        if name in paths or name not in expected:
            return
        try:
            size = path.stat().st_size
            if size != expected[name]:
                failures[name] = f"{path} has {size} bytes, expected {expected[name]}"
                return
            with path.open("rb") as handle:
                if handle.read(8) != b"GGUF\x03\x00\x00\x00":
                    failures[name] = f"{path} has an invalid GGUF v3 header"
                    return
            paths[name] = path
        except FileNotFoundError:
            pass
        except OSError as exc:
            failures[name] = f"{path}: {exc}"

    for group in groups.values():
        for ref in (group["dataset"], group["original"]):
            for base in source_roots(root, "datasets", ref):
                if base.is_dir():
                    for entry in group["files"]:
                        inspect(base / entry["name"])
    if len(paths) < len(expected):
        # A fork, a version subdirectory, or a differently named mirror can contain the same shards.
        for directory, subdirs, files in os.walk(root):
            subdirs.sort()
            for name in files:
                if name in expected and name not in paths:
                    inspect(Path(directory, name))
            if len(paths) == len(expected):
                break
    missing = []
    for group in groups.values():
        absent = [f["name"] for f in group["files"] if f["name"] not in paths]
        if absent:
            ref, version = group["dataset"], group["version"]
            details = ", ".join(failures.get(name, name) for name in absent)
            missing.append(f"Attach https://www.kaggle.com/datasets/{ref}/versions/{version}: {details}")
    if missing:
        raise FileNotFoundError("Incomplete GLM inputs.\n" + "\n".join(missing))
    return paths


def check_inputs(root, sources, groups):
    segments = resolve_segments(root, groups)
    mirrors = {g["dataset"] for g in groups.values()}
    missing = []
    for key, layout in (("dataset_sources", "datasets"), ("kernel_sources", "notebooks")):
        for ref in sources[key]:
            if ref not in mirrors and not any(p.is_dir() for p in source_roots(root, layout, ref)):
                missing.append(ref)
    for ref in sources["model_sources"]:
        owner, name, framework, variant, version = ref.split("/")
        tail = Path(name, framework.lower(), variant, version)
        if not any(p.is_dir() for p in (root / "models" / owner / tail, root / tail)):
            missing.append(ref)
    for name in sources["competition_sources"]:
        if not any(all((p / f).is_file() for f in ("train.csv", "test.csv"))
                   for p in source_roots(root, "competitions", name)):
            missing.append(name)
    if missing:
        raise FileNotFoundError("Missing Kaggle inputs: " + ", ".join(missing))
    ref = "lumibee/ntl-prefixb-full-115"
    required = ("spec.json", "flash_features.csv", "glm53_features.csv", "paired_token_features.parquet")
    for pb115 in source_roots(root, "datasets", ref):
        if all((pb115 / name).is_file() for name in required):
            spec = json.loads((pb115 / "spec.json").read_text())
            if (spec.get("format") == "ntl-prefixb-115-v1" and len(spec.get("features_54", [])) == 54
                    and len(spec.get("features_61", [])) == 61):
                return pb115, segments
    raise ValueError(f"Incomplete or incompatible PB115 input: {ref}; expected {', '.join(required)}")


def link_segments(paths, groups, temp):
    temp.mkdir(parents=True, exist_ok=True)
    base = Path(tempfile.mkdtemp(prefix="v1-segs-", dir=temp))
    for model, parts in (("flash", ("flash",)), ("glm53", ("glm53_a", "glm53_b"))):
        directory = base / model
        directory.mkdir()
        for part in parts:
            for entry in groups[part]["files"]:
                name = entry["name"]
                (directory / name).symlink_to(paths[name].resolve())
    return base / "flash", base / "glm53"
