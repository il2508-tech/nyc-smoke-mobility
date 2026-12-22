"""
Quick checks of the pieces most likely to hide a bug. Run:  python -m tests.test_core

1. AQI conversion matches EPA breakpoints, including the edges.
2. NowCast matches a hand calculation and refuses to guess through gaps.
3. Our fast Poisson fit gives the same answer as statsmodels.
4. The partial-download zip reader extracts the right files from a nested archive.
"""
import http.server
import io
import os
import tempfile
import threading
import zipfile
from pathlib import Path

os.environ.setdefault("SMOKE_SYNTHETIC", "1")

import numpy as np  # noqa: E402
import requests  # noqa: E402
import statsmodels.api as sm  # noqa: E402

from src.models import poisson_irls  # noqa: E402
from src.remote_zip import extract_months, open_remote_zip  # noqa: E402
from src.utils import AQI_CATEGORIES, aqi_category, nowcast, pm25_to_aqi  # noqa: E402


def test_aqi():
    cases = {0.0: 0, 12.0: 50, 12.1: 51, 35.4: 100, 35.5: 101, 55.4: 150, 55.5: 151,
             150.4: 200, 150.5: 201, 250.4: 300, 250.5: 301, 500.4: 500, 600.0: 500}
    got = pm25_to_aqi(list(cases))
    assert list(got) == list(cases.values()), got
    assert pm25_to_aqi([12.05])[0] == 50          # EPA truncates to one decimal first
    assert list(aqi_category([50, 51, 101, 151, 201, 301])) == AQI_CATEGORIES


def test_nowcast():
    assert np.allclose(nowcast(np.full(24, 20.0))[1:], 20.0)
    rise = np.r_[np.full(11, 10.0), 200.0]
    # w = 1 - (200 - 10) / 200 = 0.05, floored to 0.5; weights 1, 0.5, 0.25, ...
    expected = (200 + sum(10 * 0.5 ** k for k in range(1, 12))) / sum(0.5 ** k for k in range(12))
    assert abs(nowcast(rise)[-1] - expected) < 1e-9
    gap = np.array([10, 10, 10, np.nan, np.nan, 10.0])
    assert np.isnan(nowcast(gap)[4])               # only 1 of the last 3 hours: no value


def test_irls_matches_statsmodels():
    rng = np.random.default_rng(0)
    X = sm.add_constant(rng.normal(size=(800, 3)))
    y = rng.poisson(np.exp(X @ np.array([2.0, 0.3, -0.2, 0.1])))
    ref = sm.GLM(y, X, family=sm.families.Poisson()).fit().params
    assert np.allclose(poisson_irls(X, y), ref, atol=1e-6)
    w = rng.integers(0, 3, size=800).astype(float)
    ref_w = sm.GLM(y, X, family=sm.families.Poisson(), freq_weights=w).fit().params
    keep = w > 0
    assert np.allclose(poisson_irls(X[keep], y[keep], w=w[keep]), ref_w, atol=1e-6)


class RangeHandler(http.server.BaseHTTPRequestHandler):
    data = b""

    def log_message(self, *args):
        pass

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.data)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self):
        rng = self.headers.get("Range")
        if not rng:
            self.send_response(200)
            self.send_header("Content-Length", str(len(self.data)))
            self.end_headers()
            self.wfile.write(self.data)
            return
        a, b = rng.replace("bytes=", "").split("-")
        a, b = int(a), (int(b) if b else len(self.data) - 1)
        chunk = self.data[a:b + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {a}-{b}/{len(self.data)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)


def test_remote_zip():
    csv_a = "ride_id,started_at\nA,2023-06-01 10:00:00\n" * 2000
    csv_b = "ride_id,started_at\nB,2023-06-15 10:00:00\n" * 2000
    csv_may = "ride_id,started_at\nM,2023-05-02 10:00:00\n" * 2000
    noise = os.urandom(3_000_000)                  # a big April file we must NOT download
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("202306-citibike-tripdata_1.csv", csv_a)
        z.writestr("202306-citibike-tripdata_2.csv", csv_b)
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w", zipfile.ZIP_STORED) as z:
        z.writestr("2023-citibike-tripdata/202304-citibike-tripdata.zip", noise)
        z.writestr("2023-citibike-tripdata/202305-citibike-tripdata_1.csv", csv_may)
        z.writestr("2023-citibike-tripdata/202306-citibike-tripdata.zip", inner.getvalue())
        z.writestr("__MACOSX/2023-citibike-tripdata/._202306-citibike-tripdata.zip", b"junk")
    RangeHandler.data = outer.getvalue()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        session = requests.Session()
        session.trust_env = False                  # talk to localhost directly, not via a proxy
        url = f"http://127.0.0.1:{server.server_address[1]}/2023-citibike-tripdata.zip"
        zf, raw = open_remote_zip(url, session=session, buffer_size=64 * 1024)
        with tempfile.TemporaryDirectory() as tmp, zf:
            files = extract_months(zf, ["202305", "202306"], Path(tmp))
            names = sorted(f.name for f in files)
            assert names == ["202305-citibike-tripdata_1.csv", "202306-citibike-tripdata_1.csv",
                             "202306-citibike-tripdata_2.csv"], names
            assert (Path(tmp) / "202306-citibike-tripdata_2.csv").read_text(encoding="utf-8") == csv_b
        assert raw.bytes_fetched < len(RangeHandler.data) / 2, raw.bytes_fetched
    finally:
        server.shutdown()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all checks passed")
