#!/usr/bin/env bash
# Run the released notebook on the Thor's native CUDA runtime with Kaggle's path layout.
set -euo pipefail
root=${KAGGLE_PROJECT_DIR:-"$HOME/fingerprint-agent/kaggle"}
proot=${PROOT:-"$root/runtime/proot-5.5/src/proot"}
python="$root/probe-env/bin/python"
binds=(-b "$root/input:/kaggle/input" -b "$root/working:/kaggle/working" -b "$root/temp:/kaggle/temp")
model="$root/assets/qwen3-4b-base"
if [[ -d "$model" ]] && "$python" - "$root/app/assets-lock.json" "$model" <<'PY'
import hashlib, json, sys
from pathlib import Path
lock = json.loads(Path(sys.argv[1]).read_text())
for name, expected in lock["qwen_weights_sha256"].items():
    p = Path(sys.argv[2], name)
    if not p.is_file():
        sys.exit(1)
    with p.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            sys.exit(1)
PY
then
    binds+=(-b "$model:/kaggle/input/models/qwen-lm/qwen-3/transformers/4b-base/1")
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$proot" "${binds[@]}" -w /kaggle/working "$python" -m jupyter nbconvert \
    --to notebook --execute --ExecutePreprocessor.kernel_name=fingerprint-thor \
    --ExecutePreprocessor.timeout=-1 --output-dir=/kaggle/working --output=FingerprintAgent.executed.ipynb \
    "$root/app/release/FingerprintAgent.ipynb"
