"""Expose the additional pinned public Kaggle inputs as a read-only Linux filesystem."""
import argparse
import errno
import json
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from urllib.parse import urlsplit, urlunsplit

from fuse import FUSE, FuseOSError, Operations
import requests
from urllib3.exceptions import HTTPError

from public_inputs import HEADERS, kernel_files, signed_object


def source_dir(source):
    parts = source["ref"].split("/")
    if source["kind"] == "models":
        parts[2] = parts[2].lower()
    return PurePosixPath(source["kind"], *parts)


class KaggleTree(Operations):
    def __init__(self, catalog, endpoint):
        self.dirs = {"/": set()}
        self.files = {}
        self.urls = {}
        self.http = requests.Session()
        self.http.headers.update(HEADERS)
        self.endpoint = endpoint
        for source in catalog:
            base = PurePosixPath("/") / source_dir(source)
            for name, size in source["files"].items():
                relative = PurePosixPath(name)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Unexpected file path from {source['ref']}")
                path = base / relative
                self.files[str(path)] = [source, name, size]
                while path != PurePosixPath("/"):
                    self.dirs.setdefault(str(path.parent), set()).add(path.name)
                    path = path.parent

    def readdir(self, path, fh):
        if path not in self.dirs:
            raise FuseOSError(errno.ENOTDIR)
        return [".", "..", *sorted(self.dirs[path])]

    def getattr(self, path, fh=None):
        if path in self.dirs:
            return {"st_mode": stat.S_IFDIR | 0o555, "st_nlink": 2}
        if path not in self.files:
            raise FuseOSError(errno.ENOENT)
        entry = self.files[path]
        if entry[2] is None:
            self._range(entry, 0, 0)
        return {"st_mode": stat.S_IFREG | 0o444, "st_nlink": 1, "st_size": entry[2]}

    def _url(self, src, name):
        key = (src["ref"], name)
        if key not in self.urls:
            if src["kind"] == "notebooks":
                for file, url in kernel_files(src["ref"], src["version"]).items():
                    loc = urlsplit(url)
                    if loc.hostname != "www.kaggleusercontent.com" or not loc.path.startswith(f"/kf/{src['pin']}/"):
                        raise OSError(f"Unexpected notebook output origin for {src['ref']}")
                    self.urls[src["ref"], file] = url
            else:
                url = signed_object(src["kind"], src["ref"], src["version"], name)
                if not re.search(rf"/{src['kind']}/\d+/{src['pin']}/", urlsplit(url).path):
                    raise OSError(f"Unexpected storage version for {src['ref']}")
                self.urls[key] = url
        return urlsplit(self.urls[key])

    def _range(self, entry, start, end):
        src, name, size = entry
        for _ in range(3):
            try:
                loc = self._url(src, name)
                headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
                if loc.hostname == "storage.googleapis.com":
                    headers["Host"] = loc.netloc
                    loc = loc._replace(netloc=self.endpoint)
                with self.http.get(urlunsplit(loc), headers=headers, stream=True, timeout=(12, 60)) as r:
                    content_range = r.headers.get("Content-Range", "")
                    if r.status_code == 416 and content_range == "bytes */0" and size in (0, None):
                        entry[2] = 0
                        return b""
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if r.status_code == 206 and match:
                        first, last, total = map(int, match.groups())
                        if (first, last) == (start, min(end, total - 1)) and size in (None, total):
                            data = r.raw.read(last - first + 1)
                            if len(data) == last - first + 1:
                                entry[2] = total
                                return data
            except (OSError, KeyError, HTTPError, requests.RequestException):
                pass
            self.urls.pop((src["ref"], name), None)
        print(f"Unreadable {src['ref']}/{name} bytes {start}-{end}", file=sys.stderr, flush=True)
        raise FuseOSError(errno.EIO)

    def read(self, path, size, offset, fh):
        entry = self.files[path]
        length = entry[2] if entry[2] is not None else self.getattr(path)["st_size"]
        end = min(offset + size, length) - 1
        return b"" if end < offset else self._range(entry, offset, end)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("mountpoint", type=Path)
    parser.add_argument("--link-root", type=Path, help="Link the live files into this Kaggle input tree")
    parser.add_argument("--gcs-endpoint", choices=("storage.googleapis.com", "storage-download.googleapis.com"),
                        default="storage.googleapis.com")
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text())
    point = args.mountpoint.resolve()
    point.mkdir(parents=True, exist_ok=True)
    if any(point.iterdir()):
        parser.error("Use an empty mountpoint")
    tree = KaggleTree(catalog, args.gcs_endpoint)
    if args.link_root:
        for src in catalog:
            rel = source_dir(src)
            dest = args.link_root / rel
            if dest.is_symlink():
                if dest.readlink() != point / rel:
                    continue
                dest.unlink()
            # Real directory trees allow Path.rglob and os.walk to discover every mounted model.
            for name in src["files"]:
                path = dest / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.is_symlink() and not path.exists():
                    path.symlink_to(point / rel / name)
    FUSE(tree, str(point), foreground=True, ro=True, nothreads=True)


if __name__ == "__main__":
    main()
