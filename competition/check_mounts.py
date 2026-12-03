"""Check a Linux input tree using the notebook's own mount resolver."""
import argparse
import json
from pathlib import Path
import tempfile

from kaggle_inputs import check_inputs, link_segments, resolve_segments


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--glm-only", action="store_true", help="Check the 25 GLM weight shards")
    parser.add_argument("--metadata", type=Path, default=here / "release/kernel-metadata.template.json")
    args = parser.parse_args()
    groups = json.loads((here / "glm-segments.json").read_text())
    if args.glm_only:
        paths = resolve_segments(args.input, groups)
    else:
        meta = json.loads(args.metadata.read_text())
        sources = {key: meta[key] for key in ("competition_sources", "dataset_sources", "kernel_sources", "model_sources")}
        pb115, paths = check_inputs(args.input, sources, groups)
        print(f"{sum(map(len, sources.values()))} inputs, PB115 at {pb115}")
    with tempfile.TemporaryDirectory() as tmp:
        flash, glm = link_segments(paths, groups, Path(tmp))
        counts = [len(list(directory.iterdir())) for directory in (flash, glm)]
        if counts != [6, 19]:
            raise ValueError(f"Expected 6 Flash and 19 GLM-5.3 links, found {counts}")
        with next(iter(sorted(flash.iterdir()))).open("rb") as f:
            f.seek(-32, 2)
            if len(f.read(32)) != 32:
                raise OSError("Could not read the last 32 bytes of the first Flash shard")
    print(json.dumps({"glm_shards": len(paths), "glm_bytes": sum(p.stat().st_size for p in paths.values()),
                      "flash_links": counts[0], "glm53_links": counts[1], "tail_bytes_read": 32}))


if __name__ == "__main__":
    main()
