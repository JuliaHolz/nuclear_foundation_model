"""Read a remote zip over HTTP range requests: list its members, or fetch selected members
without downloading the whole bundle.

Why: the brief asks to download each 10x output bundle and keep only the files the
pipeline needs. Zips keep a table of contents (the central directory) at the end, so
we can read that table, then request only the byte ranges of the members we want.
Result is byte-identical to unzipping the full download; each member's CRC32 (stored
in the zip) is checked after fetching.

Resumable: a stored (uncompressed) member is fetched into <name>.part and resumed from
its current length; a finished member whose size and CRC match is skipped.
Deflated members are re-streamed from the start if interrupted.

Usage:
  python -I scripts/remote_zip.py list  URL OUT_TSV
  python -I scripts/remote_zip.py fetch URL OUT_DIR MEMBER [MEMBER ...] [--log LOG]
"""
import io
import os
import sys
import time
import zipfile
import zlib
import urllib.request

CHUNK = 8 * 1024 * 1024
UA = {"User-Agent": "xenium-fetch/0.1"}  # 10x CDN returns 403 to the default Python-urllib agent


def http_range(url, start, end, tries=8):
    """Bytes [start, end] inclusive."""
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", **UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise IOError(f"server ignored Range (HTTP {r.status})")
                return r.read()
        except Exception as e:  # network hiccup: back off and retry
            if i == tries - 1:
                raise
            time.sleep(min(60, 2 ** i))
            print(f"  retry {i+1} range {start}-{end}: {e}", file=sys.stderr)


def remote_size(url):
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


class HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP, with a small read-ahead cache."""

    def __init__(self, url):
        self.url, self.size, self.pos = url, remote_size(url), 0
        self._buf_start, self._buf = 0, b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        b0 = self.pos - self._buf_start
        if not (0 <= b0 and b0 + n <= len(self._buf)):
            want = max(n, 1024 * 1024)
            end = min(self.size, self.pos + want) - 1
            self._buf_start, self._buf = self.pos, http_range(self.url, self.pos, end)
            b0 = 0
        out = self._buf[b0:b0 + n]
        self.pos += len(out)
        return out


def safe_target(out_dir, name):
    path = os.path.normpath(os.path.join(out_dir, name))
    if not path.startswith(os.path.abspath(out_dir) + os.sep):
        raise ValueError(f"unsafe member path {name!r}")
    return path


def file_crc(path):
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            crc = zlib.crc32(chunk, crc)
    return crc


def data_offset(hf, zi):
    """Offset of member data: local header (30 bytes + name + extra) after header_offset."""
    hf.seek(zi.header_offset)
    h = hf.read(30)
    assert h[:4] == b"PK\x03\x04", "bad local header"
    n, m = int.from_bytes(h[26:28], "little"), int.from_bytes(h[28:30], "little")
    return zi.header_offset + 30 + n + m


def fetch_member(hf, zf, zi, out_dir):
    target = safe_target(os.path.abspath(out_dir), zi.filename)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.exists(target) and os.path.getsize(target) == zi.file_size and file_crc(target) == zi.CRC:
        return target, "exists"
    part = target + ".part"
    if zi.compress_type == zipfile.ZIP_STORED:
        start = data_offset(hf, zi)
        have = os.path.getsize(part) if os.path.exists(part) else 0
        with open(part, "ab") as f:
            while have < zi.file_size:
                end = min(zi.file_size, have + CHUNK) - 1
                f.write(http_range(hf.url, start + have, start + end))
                have = end + 1
    else:
        with zf.open(zi) as src, open(part, "wb") as f:  # zipfile checks CRC on read
            while chunk := src.read(CHUNK):
                f.write(chunk)
    if os.path.getsize(part) != zi.file_size or file_crc(part) != zi.CRC:
        os.remove(part)
        raise IOError(f"size/CRC mismatch for {zi.filename}")
    os.replace(part, target)
    return target, "fetched"


def main():
    cmd, url = sys.argv[1], sys.argv[2]
    hf = HttpFile(url)
    zf = zipfile.ZipFile(hf)
    if cmd == "list":
        with open(sys.argv[3], "w") as f:
            f.write("name\tfile_size\tcompress_size\tcompress_type\n")
            for zi in zf.infolist():
                f.write(f"{zi.filename}\t{zi.file_size}\t{zi.compress_size}\t{zi.compress_type}\n")
        print(f"{len(zf.infolist())} members, zip {hf.size/1e9:.2f} GB")
    elif cmd == "fetch":
        args = sys.argv[3:]
        log = None
        if "--log" in args:
            i = args.index("--log")
            log, args = args[i + 1], args[:i] + args[i + 2:]
        out_dir, wanted = args[0], args[1:]
        byname = {zi.filename: zi for zi in zf.infolist()}
        missing = [w for w in wanted if w not in byname]
        if missing:
            raise SystemExit(f"members not in zip: {missing}")
        for w in wanted:
            zi = byname[w]
            t0 = time.time()
            path, status = fetch_member(hf, zf, zi, out_dir)
            line = (f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{url}\t{w}\t{zi.file_size}\t"
                    f"crc32={zi.CRC:08x}\t{status}\t{time.time()-t0:.0f}s\t{path}")
            print(line)
            if log:
                with open(log, "a") as f:
                    f.write(line + "\n")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
