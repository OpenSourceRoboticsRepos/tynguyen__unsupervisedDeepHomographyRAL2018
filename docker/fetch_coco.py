#!/usr/bin/env python3
"""Download a deterministic subset of MS-COCO 2014 images (official server only).

The image names are read from the central directory of the official zip
(train2014.zip / test2014.zip) with HTTP range requests, so the multi-GB
archive is never downloaded; the selected images are then fetched one by one
from http://images.cocodataset.org/<split>/<name>.

usage: fetch_coco.py SPLIT OUT_DIR NUM [--offset K] [--threads T]
"""
import argparse
import io
import os
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

BASE = "http://images.cocodataset.org"


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP range requests."""

    def __init__(self, url):
        super().__init__()
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self.cache = b""
        self.cache_start = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def _fetch(self, start, end):
        req = urllib.request.Request(self.url, headers={"Range": "bytes=%d-%d" % (start, end)})
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.read()

    def readinto(self, b):
        n = len(b)
        if n == 0 or self.pos >= self.size:
            return 0
        # Serve from a 4 MB block cache so the central directory takes few requests
        if not (self.cache_start <= self.pos < self.cache_start + len(self.cache)):
            self.cache_start = self.pos
            self.cache = self._fetch(self.pos, min(self.pos + max(n, 4 << 20), self.size) - 1)
        off = self.pos - self.cache_start
        chunk = self.cache[off:off + n]
        b[:len(chunk)] = chunk
        self.pos += len(chunk)
        return len(chunk)


def list_names(split, cache):
    if os.path.exists(cache):
        with open(cache) as f:
            return [x.strip() for x in f if x.strip()]
    raw = HttpRangeFile("%s/zips/%s.zip" % (BASE, split))
    # Buffer the reads so the central directory comes in a few large requests
    zf = zipfile.ZipFile(raw)
    names = sorted(os.path.basename(n) for n in zf.namelist() if n.lower().endswith(".jpg"))
    with open(cache, "w") as f:
        f.write("\n".join(names) + "\n")
    return names


def fetch(split, name, out_dir):
    dst = os.path.join(out_dir, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return 0
    for _ in range(5):
        try:
            with urllib.request.urlopen("%s/%s/%s" % (BASE, split, name), timeout=120) as r:
                data = r.read()
            with open(dst + ".part", "wb") as f:
                f.write(data)
            os.replace(dst + ".part", dst)
            return len(data)
        except OSError as e:
            err = e
    print("failed:", name, err, file=sys.stderr)
    return -1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["train2014", "val2014", "test2014"])
    p.add_argument("out_dir")
    p.add_argument("num", type=int)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--threads", type=int, default=32)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    names = list_names(a.split, os.path.join(a.out_dir, "..", "%s_names.txt" % a.split))
    sel = names[a.offset:a.offset + a.num]
    print("[fetch] %s: %d names in archive, fetching %d" % (a.split, len(names), len(sel)), flush=True)
    done = 0
    total = 0
    fails = 0
    with ThreadPoolExecutor(a.threads) as ex:
        for n in ex.map(lambda nm: fetch(a.split, nm, a.out_dir), sel):
            done += 1
            if n < 0:
                fails += 1
            else:
                total += n
            if done % 500 == 0:
                print("[fetch] %d/%d (%.1f MB new)" % (done, len(sel), total / 1e6), flush=True)
    print("[fetch] done: %d images, %d failed, %.1f MB downloaded" % (len(sel) - fails, fails, total / 1e6), flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
