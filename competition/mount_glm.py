"""Mount the three public GLM datasets read-only under a Linux Kaggle input tree."""
import argparse
import base64
import errno
import json
from pathlib import Path, PurePosixPath
import stat
import sys
from urllib.parse import quote, urlsplit, urlunsplit

import requests
from fuse import FUSE, FuseOSError, Operations


class GlmMirror(Operations):
    def __init__(self, groups, endpoint):
        self.directories = {"/": []}
        self.files = {}
        for group in groups.values():
            ref = group["dataset"]
            slug = ref.split("/")[1]
            directory = "/" + slug
            self.directories["/"].append(slug)
            self.directories[directory] = [f["name"] for f in group["files"]]
            for f in group["files"]:
                url = (f"https://www.kaggle.com/api/v1/datasets/download/{ref}/{quote(f['name'])}"
                       f"?datasetVersionNumber={group['version']}")
                self.files[directory + "/" + f["name"]] = (f, url)
        self.signed = {}
        self.endpoint = endpoint
        self.http = requests.Session()
        self.http.headers["User-Agent"] = "KaggleApi/1.8.0"

    def getattr(self, path, fh=None):
        if path in self.directories:
            return {"st_mode": stat.S_IFDIR | 0o555, "st_nlink": 2}
        if path in self.files:
            return {"st_mode": stat.S_IFREG | 0o444, "st_nlink": 1, "st_size": self.files[path][0]["bytes"]}
        raise FuseOSError(errno.ENOENT)

    def readdir(self, path, fh):
        if path not in self.directories:
            raise FuseOSError(errno.ENOTDIR)
        return [".", "..", *self.directories[path]]

    def read(self, path, size, offset, fh):
        entry, api_url = self.files[path]
        end = min(offset + size, entry["bytes"]) - 1
        if end < offset:
            return b""
        for attempt in range(3):
            try:
                if path not in self.signed:
                    with self.http.get(api_url, headers={"Accept": "application/json"}, allow_redirects=False,
                                       stream=True, timeout=(10, 30)) as redirect:
                        signed = urlsplit(redirect.headers.get("Location", ""))
                        if not redirect.is_redirect or signed.scheme != "https" or signed.hostname != "storage.googleapis.com":
                            continue
                        self.signed[path] = signed
                signed = self.signed[path]
                # Cloud Storage signs the original Host value, including its explicit port.
                url = urlunsplit(signed._replace(netloc=self.endpoint))
                headers = {"Host": signed.netloc, "Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"}
                with self.http.get(url, headers=headers, stream=True, timeout=(10, 60)) as response:
                    checksum = base64.b64encode(bytes.fromhex(entry["md5"])).decode()
                    valid = (response.status_code == 206 and
                             response.headers.get("Content-Range") == f"bytes {offset}-{end}/{entry['bytes']}" and
                             "md5=" + checksum in [v.strip() for v in response.headers.get("x-goog-hash", "").split(",")])
                    if valid:
                        data = response.raw.read(end - offset + 1)
                        if len(data) == end - offset + 1:
                            return data
            except (OSError, requests.RequestException):
                pass
            self.signed.pop(path, None)
        print(f"Failed to read {PurePosixPath(path).name} at {offset}-{end}", file=sys.stderr, flush=True)
        raise FuseOSError(errno.EIO)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mountpoint", type=Path, help="The empty input/datasets/tbn12321 directory")
    p.add_argument("--lock", type=Path, default=Path(__file__).with_name("glm-segments.json"))
    p.add_argument("--gcs-endpoint", choices=("storage.googleapis.com", "storage-download.googleapis.com"),
                   default="storage.googleapis.com")
    args = p.parse_args()
    args.mountpoint.mkdir(parents=True, exist_ok=True)
    if any(args.mountpoint.iterdir()):
        p.error("Use an empty mountpoint")
    groups = json.loads(args.lock.read_text())
    FUSE(GlmMirror(groups, args.gcs_endpoint), str(args.mountpoint.resolve()), foreground=True, ro=True, nothreads=True)


if __name__ == "__main__":
    main()
