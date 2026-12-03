"""Resolve the public dataset, model and notebook files for the release's exact Kaggle pins."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.parse import quote, urlsplit

import requests


API = "https://api.kaggle.com/v1/"
WEB = "https://www.kaggle.com/api/v1/"
HEADERS = {"User-Agent": "KaggleApi/1.8.0", "Accept": "application/json"}


def rpc(method, params):
    r = requests.post(API + method, json=params, headers=HEADERS, timeout=(15, 90))
    r.raise_for_status()
    return r.json()


def get_json(path, params=None):
    r = requests.get(WEB + path, params=params, headers=HEADERS, timeout=(15, 90))
    r.raise_for_status()
    return r.json()


def list_pages(request, field):
    token = ""
    seen = set()
    while True:
        page = request(token)
        yield from page.get(field, [])
        token = page.get("nextPageToken")
        if not token:
            return
        if token in seen:
            raise ValueError("Kaggle returned a repeated page token")
        seen.add(token)


def model_params(ref):
    owner, model, framework, variant, version = ref.split("/")
    return dict(ownerSlug=owner, modelSlug=model, framework="MODEL_FRAMEWORK_" + framework.upper(),
                instanceSlug=variant, versionNumber=int(version))


def signed_object(kind, ref, version, name):
    if kind == "datasets":
        r = requests.get(WEB + "datasets/download/" + ref + "/" + quote(name, safe=""),
                         params={"datasetVersionNumber": version}, headers=HEADERS,
                         allow_redirects=False, stream=True, timeout=(15, 45))
    else:
        r = requests.post(API + "models.ModelApiService/DownloadModelInstanceVersion",
                          json={**model_params(ref), "path": name}, headers=HEADERS,
                          allow_redirects=False, stream=True, timeout=(15, 45))
    with r:
        r.raise_for_status()
        loc = urlsplit(r.headers.get("Location", ""))
        if not r.is_redirect or loc.scheme != "https" or loc.hostname != "storage.googleapis.com":
            raise IOError(f"Kaggle returned no storage object for {ref}/{name}")
        return loc.geturl()


def kernel_files(ref, version):
    owner, slug = ref.split("/")
    body = dict(userName=owner, kernelSlug=slug, versionLabel=f"v{version}", pageSize=100)
    def request(token):
        return rpc("kernels.KernelsApiService/ListKernelSessionOutput", {**body, "pageToken": token})
    return {f["fileName"]: f["url"] for f in list_pages(request, "files")}


def catalog_source(kind, ref, pins):
    if kind == "models":
        params = model_params(ref)
        def request(token):
            return rpc("models.ModelApiService/ListModelInstanceVersionFiles", {**params, "pageSize": 100,
                                                                               "pageToken": token})
        files = {f["name"]: int(f["size"]) for f in list_pages(request, "files")}
        name = "config.json" if "config.json" in files else next(iter(files))
        url = signed_object(kind, ref, params["versionNumber"], name)
        version_id = int(re.search(r"/models/\d+/(\d+)/", urlsplit(url).path)[1])
        if version_id in pins:
            return dict(kind=kind, ref=ref, version=params["versionNumber"], pin=version_id, files=files)
    elif kind == "datasets":
        latest = int(get_json("datasets/view/" + ref)["currentVersionNumber"])
        for version in range(latest, 0, -1):
            def request(token):
                return get_json("datasets/list/" + ref, {"datasetVersionNumber": version,
                                                         "pageSize": 1000, "pageToken": token})
            first = request("")
            entries = first.get("datasetFiles", [])
            if not entries:
                continue
            url = signed_object(kind, ref, version, entries[0]["name"])
            version_id = int(re.search(r"/datasets/\d+/(\d+)/", urlsplit(url).path)[1])
            if version_id in pins:
                rows = list_pages(lambda t: request(t) if t else first, "datasetFiles")
                files = {f["name"]: int(f["totalBytes"]) for f in rows}
                return dict(kind=kind, ref=ref, version=version, pin=version_id, files=files)
    else:
        latest = int(get_json("kernels/pull/" + ref)["metadata"]["currentVersionNumber"])
        for version in range(latest, 0, -1):
            urls = kernel_files(ref, version)
            if not urls:
                continue
            ids = {int(re.search(r"/kf/(\d+)/", urlsplit(u).path)[1]) for u in urls.values()}
            if len(ids) == 1 and next(iter(ids)) in pins:
                return dict(kind=kind, ref=ref, version=version, pin=ids.pop(), files=dict.fromkeys(urls))
    raise FileNotFoundError(f"Kaggle did not return the pinned {kind} version for {ref}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    meta = json.loads((args.release / "kernel-metadata.template.json").read_text())
    notebook = json.loads((args.release / meta["code_file"]).read_text())
    sources = notebook["metadata"]["kaggle"]["dataSources"]
    groups = json.loads(Path(__file__).with_name("glm-segments.json").read_text())
    glm = {g["dataset"] for g in groups.values()}
    tasks = []
    for kind, key, pin_type in (("datasets", "dataset_sources", "datasetVersion"), ("notebooks", "kernel_sources", "kernelVersion"),
                                ("models", "model_sources", "modelInstanceVersion")):
        pins = {s["sourceId"] for s in sources if s["sourceType"] == pin_type}
        tasks.extend((kind, ref, pins) for ref in meta[key] if ref not in glm)
    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(lambda args: catalog_source(*args), tasks))
    for item in rows:
        if not item["files"] or all(Path(n).name.lower().startswith(("readme", "license")) for n in item["files"]):
            raise ValueError(f"No payload files in {item['ref']}")
    if len({(r["kind"], r["pin"]) for r in rows}) != len(tasks):
        raise ValueError("Expected a distinct Kaggle pin for every source")
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    tmp.replace(args.out)
    print(f"Verified {len(rows)} additional inputs with {sum(len(r['files']) for r in rows)} files")


if __name__ == "__main__":
    main()
