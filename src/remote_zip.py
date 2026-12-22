"""
Read files out of a zip archive that sits on a web server, without downloading all of it.

Citi Bike publishes 2023 as ONE 1.6 GB zip. We only need May-July. A zip keeps a table of
contents at its end, so we can ask the server for just that, then for just the bytes of the
files we want (HTTP "Range" requests). If the server refuses, the caller falls back to a
normal full download.
"""
import io
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import requests


class RangeNotSupported(Exception):
    pass


class HTTPRangeFile(io.RawIOBase):
    """A read-only, seekable 'file' whose bytes live on a server."""

    def __init__(self, url, session=None, timeout=120):
        super().__init__()
        self.url = url
        self.timeout = timeout
        self.session = session or requests.Session()
        head = self.session.head(url, timeout=timeout, allow_redirects=True,
                                 headers={"Accept-Encoding": "identity"})
        head.raise_for_status()
        if head.headers.get("Accept-Ranges", "").lower() != "bytes":
            raise RangeNotSupported(f"{url} does not accept range requests")
        self.size = int(head.headers["Content-Length"])
        self._pos = 0
        self.bytes_fetched = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            new = offset
        elif whence == io.SEEK_CUR:
            new = self._pos + offset
        elif whence == io.SEEK_END:
            new = self.size + offset
        else:
            raise ValueError(f"bad whence {whence}")
        if new < 0:
            raise ValueError("negative seek position")
        self._pos = new
        return self._pos

    def readinto(self, buf):
        if self._pos >= self.size or len(buf) == 0:
            return 0
        end = min(self._pos + len(buf), self.size) - 1
        headers = {"Range": f"bytes={self._pos}-{end}", "Accept-Encoding": "identity"}
        for attempt in range(6):
            try:
                r = self.session.get(self.url, headers=headers, timeout=self.timeout)
                if r.status_code != 206:
                    raise OSError(f"server answered {r.status_code} to a range request")
                data = r.content
                break
            except (requests.RequestException, OSError):
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)
        n = len(data)
        buf[:n] = data
        self._pos += n
        self.bytes_fetched += n
        return n


def open_remote_zip(url, session=None, buffer_size=4 * 1024 * 1024):
    raw = HTTPRangeFile(url, session=session)
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=buffer_size)), raw


MONTH_RE = re.compile(r"(\d{6})-citibike-tripdata")
MONTH_NAMES = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
               "october", "november", "december"]


def month_from_path(name, year="2023"):
    """Find the YYYYMM a member belongs to: from its file name, else from a folder like '6_June'."""
    found = MONTH_RE.search(name)
    if found:
        return found.group(1)
    low = name.lower()
    for i, m in enumerate(MONTH_NAMES, start=1):
        if re.search(rf"(^|[/_\-\s\d]){m}([/_\-\s.]|$)", low):
            return f"{year}{i:02d}"
    return None


def extract_months(zf, months, dest_dir, parent_month=None, chunk=8 * 1024 * 1024):
    """Copy the trip CSVs for `months` out of a zip, opening nested monthly zips if there are any.

    Works whether the archive holds CSVs directly (2023-citibike-tripdata/202306-..._1.csv)
    or one zip per month (2023-citibike-tripdata/202306-citibike-tripdata.zip).
    Returns the list of CSV paths written.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for info in zf.infolist():
        name = info.filename
        base = name.rsplit("/", 1)[-1]
        if info.is_dir() or name.startswith("__MACOSX") or base.startswith("._") or not base:
            continue
        month = month_from_path(base) or month_from_path(name) or parent_month
        if month is None or month not in months:
            continue
        low = base.lower()
        if low.endswith(".csv"):
            out_name = base if MONTH_RE.search(base) else f"{month}-citibike-tripdata-{base}"
            out = dest_dir / out_name
            if out.exists() and out.stat().st_size == info.file_size:
                written.append(out)
                continue
            tmp = out.with_suffix(".csv.part")
            with zf.open(info) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, chunk)
            tmp.replace(out)
            written.append(out)
        elif low.endswith(".zip"):
            # A zip inside the zip: copy it to a temporary local file first (one pass over
            # the network), then open it normally.
            with tempfile.TemporaryDirectory() as tmpdir:
                local = Path(tmpdir) / base
                with zf.open(info) as src, open(local, "wb") as dst:
                    shutil.copyfileobj(src, dst, chunk)
                with zipfile.ZipFile(local) as inner:
                    written += extract_months(inner, months, dest_dir, parent_month=month, chunk=chunk)
    return sorted(set(written))
