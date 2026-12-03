"""Prepare the two files the official Kaggle CLI needs for a private notebook version."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("username", help="Your Kaggle profile handle")
    p.add_argument("--release", type=Path, default=Path(__file__).resolve().parent / "release")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--for-verification", action="store_true",
                   help="Stage a newly built release for its first private Kaggle preview")
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.username):
        p.error("Enter the Kaggle profile handle.")
    meta = json.loads((args.release / "kernel-metadata.template.json").read_text(encoding="utf-8"))
    nb = args.release / meta["code_file"]
    digest = hashlib.sha256(nb.read_bytes()).hexdigest()
    if not args.for_verification:
        evidence = [args.release / name for name in ("verification.json", "kaggle-preview.json")]
        if not any(path.is_file() and json.loads(path.read_text(encoding="utf-8"))["notebook_sha256"] == digest
                   for path in evidence):
            raise ValueError("The notebook differs from the verified artifact. Use --for-verification for a private preview.")
    meta["id"] = args.username + "/" + meta["id"].split("/", 1)[1]
    if not meta["is_private"] or meta["enable_internet"]:
        raise ValueError("The competition preview requires a private notebook with internet disabled.")
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(nb, args.out / nb.name)
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta["id"])


if __name__ == "__main__":
    main()
