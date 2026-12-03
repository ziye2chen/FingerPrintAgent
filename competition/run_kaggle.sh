#!/usr/bin/env bash
# Run on an x86_64 Linux compute node with SingularityCE or Apptainer.
set -euo pipefail
root=${KAGGLE_PROJECT_DIR:-"$HOME/fingerprintagent_kaggle"}
release=${KAGGLE_RELEASE_DIR:-"$root/app/release"}
runtime=$(command -v apptainer || command -v singularity)
digest=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["docker_image"].split("@")[1])' "$release/kernel-metadata.template.json")
image="$root/images/kaggle-gpu-${digest#sha256:}.sif"
mkdir -p "$root"/{images,inputs,working,temp}

case "${1:-smoke}" in
    image)
        [[ -f "$image" ]] && exit 0
        scratch=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/fingerprint-kaggle.XXXXXXXX")
        trap 'rm -rf -- "$scratch"' EXIT
        export SINGULARITY_TMPDIR="$scratch" APPTAINER_TMPDIR="$scratch"
        src="docker://gcr.io/kaggle-gpu-images/python@$digest"
        if [[ -n "${KAGGLE_OCI_DIR:-}" ]]; then
            python3 - "$KAGGLE_OCI_DIR" "$digest" <<'PY'
import hashlib, json, sys
from pathlib import Path
base = Path(sys.argv[1])
digest = sys.argv[2]
index = json.loads((base / "index.json").read_text())
assert [m["digest"] for m in index["manifests"]] == [digest]
def verify(d):
    path = base / "blobs" / "sha256" / d.split(":")[1]
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(part)
    if "sha256:" + h.hexdigest() != d:
        raise ValueError("Incorrect OCI digest for " + path.name)
    return path
manifest = json.loads(verify(digest).read_text())
for item in [manifest["config"]] + manifest["layers"]:
    verify(item["digest"])
PY
            tar -cf "$scratch/kaggle.oci.tar" -C "$KAGGLE_OCI_DIR" oci-layout index.json blobs
            src="oci-archive:$scratch/kaggle.oci.tar"
        fi
        "$runtime" build --disable-cache "$scratch/kaggle.sif" "$src"
        target=$(mktemp "$root/images/.kaggle-XXXXXXXX")
        cp "$scratch/kaggle.sif" "$target"
        chmod 600 "$target"
        mv "$target" "$image"
        ;;
    smoke|notebook)
        mounts=(--cleanenv --nv --bind "$root/inputs:/kaggle/input:ro"
                --bind "$root/working:/kaggle/working" --bind "$root/temp:/kaggle/temp"
                --bind "$release:/fingerprint-release:ro" --pwd /kaggle/working)
        if [[ "${1:-smoke}" == smoke ]]; then
            "$runtime" exec "${mounts[@]}" "$image" python -c \
                'import json,sys,torch; from pathlib import Path; a=torch.arange(4,device="cuda"); assert a.sum().item()==6; assert all(Path("/kaggle",n).is_dir() for n in ("input","working","temp")); print(json.dumps(dict(python=sys.version.split()[0],torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0))))'
        else
            "$runtime" exec "${mounts[@]}" "$image" jupyter nbconvert --to notebook --execute \
                --ExecutePreprocessor.timeout=-1 --output-dir=/kaggle/working --output=executed.ipynb \
                /fingerprint-release/FingerprintAgent.ipynb
        fi
        ;;
    *) echo "Usage: $0 image|smoke|notebook" >&2; exit 2 ;;
esac
