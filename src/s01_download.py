"""
Step 0: get the raw data.

Required: Citi Bike trips, EPA hourly PM2.5, Open-Meteo weather.
Optional (the analysis skips a part if one fails): 311 complaints, subway ridership,
neighborhood boundaries, Census income.

Every file is saved under data/raw/ and never edited afterwards. If a file is already
there, it is not downloaded again, so you can re-run safely.
"""
import json
import zipfile

import requests

from . import config as C
from .remote_zip import extract_months, open_remote_zip
from .utils import ensure_dirs, log

MB = 1024 * 1024


def _session():
    s = requests.Session()
    s.headers.update({"User-Agent": "nyc-smoke-mobility (student research project)"})
    return s


def download_file(url, dest, session, params=None, min_bytes=1000):
    """Stream a file to disk with a progress line every 50 MB. Skips files we already have."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > min_bytes:
        log(f"  already have {dest.name}")
        return dest
    tmp = dest.with_name(dest.name + ".part")
    with session.get(url, params=params, stream=True, timeout=300) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        done, next_report = 0, 50 * MB
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=MB):
                f.write(chunk)
                done += len(chunk)
                if done >= next_report:
                    of = f" of {total / MB:,.0f}" if total else ""
                    log(f"    {dest.name}: {done / MB:,.0f}{of} MB")
                    next_report += 50 * MB
    tmp.replace(dest)
    log(f"  saved {dest.name} ({dest.stat().st_size / MB:,.1f} MB)")
    return dest


def get_json(url, session, params, dest, timeout=300):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 2:
        log(f"  already have {dest.name}")
        return json.loads(dest.read_text(encoding="utf-8"))
    r = session.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    dest.write_text(json.dumps(data), encoding="utf-8")
    log(f"  saved {dest.name}")
    return data


# ---------------------------------------------------------------- Citi Bike
def get_citibike(session=None, offline=False):
    dest = C.RAW / "citibike" / "csv"
    have = sorted(dest.glob("*.csv")) if dest.exists() else []
    if have and all(any(f.name.startswith(m) for f in have) for m in C.MONTHS):
        log(f"Citi Bike: {len(have)} CSV files already extracted")
        return have

    local_zip = C.RAW / "citibike" / "2023-citibike-tripdata.zip"
    if local_zip.exists():
        log("Citi Bike: extracting May-July from the local 2023 archive")
        with zipfile.ZipFile(local_zip) as zf:
            files = extract_months(zf, C.MONTHS, dest)
    elif offline:
        raise FileNotFoundError(f"No Citi Bike data at {dest} or {local_zip}")
    else:
        try:
            log("Citi Bike: reading the 2023 archive straight from the server (only May-July)")
            zf, raw = open_remote_zip(C.CITIBIKE_YEAR_ZIP)
            with zf:
                files = extract_months(zf, C.MONTHS, dest)
            log(f"  fetched {raw.bytes_fetched / MB:,.0f} MB of the {raw.size / MB:,.0f} MB archive")
        except Exception as e:  # any problem with the partial download: fall back to the plain one
            log(f"  partial download failed ({e}); downloading the whole archive instead (about 1.6 GB)")
            download_file(C.CITIBIKE_YEAR_ZIP, local_zip, session or _session())
            with zipfile.ZipFile(local_zip) as zf:
                files = extract_months(zf, C.MONTHS, dest)

    found = {m for m in C.MONTHS if any(f.name.startswith(m) for f in files)}
    missing = set(C.MONTHS) - found
    if missing:
        raise RuntimeError(f"Citi Bike archive had no trip files for {sorted(missing)}")
    log(f"  {len(files)} CSV files ready in {dest}")
    return files


# ---------------------------------------------------------------- EPA air quality
def get_epa(session):
    for code, url in C.EPA_HOURLY.items():
        dest = C.RAW / "epa" / url.rsplit("/", 1)[-1]
        try:
            download_file(url, dest, session)
        except requests.RequestException as e:
            if code == "88101":
                raise
            log(f"  optional EPA file {dest.name} failed ({e}); continuing with 88101 only")


# ---------------------------------------------------------------- weather
def _is_noaa_csv(path):
    """A real NOAA file starts with a header row naming STATION and DATE. Some servers answer a
    missing file with a web page instead of an error, so check before trusting the download."""
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:400]
    except OSError:
        return False
    return "STATION" in head and "DATE" in head and "<html" not in head.lower()


def get_noaa(session, dest):
    if dest.exists() and _is_noaa_csv(dest):
        log(f"  already have {dest.name}")
        return
    dest.unlink(missing_ok=True)  # drop a bad earlier download, e.g. a web page saved as .csv
    for url in C.NOAA_ISD_URLS:
        try:
            download_file(url, dest, session)
        except requests.RequestException as e:
            log(f"  {url} failed ({type(e).__name__})")
            dest.unlink(missing_ok=True)
            continue
        if _is_noaa_csv(dest):
            log(f"  using {url}")
            return
        log(f"  {url} sent a web page, not data; trying the next source")
        dest.unlink(missing_ok=True)
    raise RuntimeError("Could not download NOAA weather data from any source.")


def get_weather(session):
    """Hourly weather for Central Park. First choice: Open-Meteo. Backup: NOAA's station data,
    for networks where Open-Meteo is blocked or very slow."""
    out = C.RAW / "weather"
    meteo, noaa = out / "open_meteo_hourly.json", out / "noaa_central_park_2023.csv"
    if meteo.exists() and meteo.stat().st_size > 2:
        log(f"  already have {meteo.name}")
        return
    if noaa.exists() and _is_noaa_csv(noaa):
        log(f"  already have {noaa.name}")
        return
    params = {
        **C.WEATHER_POINT,
        "start_date": C.STUDY_START,
        "end_date": C.STUDY_END,
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
        "timezone": C.TIMEZONE,
    }
    try:
        get_json(C.OPEN_METEO, session, params, meteo, timeout=30)
    except requests.RequestException as e:
        log(f"  Open-Meteo unreachable ({type(e).__name__}); using NOAA station data instead")
        get_noaa(session, noaa)


# ---------------------------------------------------------------- 311 complaints
def _socrata_headers():
    return {"X-App-Token": C.SOCRATA_APP_TOKEN} if C.SOCRATA_APP_TOKEN else {}


def get_311(session):
    out = C.RAW / "nyc311" / "air_quality_complaints.json"
    if not (out.exists() and out.stat().st_size > 2):
        rows, offset, limit = [], 0, 50000
        where = (f"created_date between '{C.STUDY_START}T00:00:00' and '{C.STUDY_END}T23:59:59' "
                 f"AND complaint_type = 'Air Quality'")
        while True:
            params = {
                "$select": "unique_key,created_date,complaint_type,descriptor,incident_zip,borough",
                "$where": where, "$order": "unique_key", "$limit": limit, "$offset": offset,
            }
            r = session.get(C.NYC311, params=params, headers=_socrata_headers(), timeout=300)
            r.raise_for_status()
            page = r.json()
            rows += page
            if len(page) < limit:
                break
            offset += limit
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows), encoding="utf-8")
        log(f"  saved {out.name} ({len(rows):,} complaints)")
    else:
        log(f"  already have {out.name}")

    params = {
        "$select": "date_trunc_ymd(created_date) AS day_start, count(*) AS n_requests",
        "$where": f"created_date between '{C.STUDY_START}T00:00:00' and '{C.STUDY_END}T23:59:59'",
        "$group": "date_trunc_ymd(created_date)", "$order": "day_start", "$limit": 1000,
    }
    get_json(C.NYC311, session, params, C.RAW / "nyc311" / "daily_totals.json")


# ---------------------------------------------------------------- subway
def get_subway(session):
    params = {
        "$select": "date_trunc_ymd(transit_timestamp) AS day_start, sum(ridership) AS ridership",
        "$where": (f"transit_timestamp between '{C.STUDY_START}T00:00:00' and "
                   f"'{C.STUDY_END}T23:59:59' AND transit_mode = 'subway'"),
        "$group": "date_trunc_ymd(transit_timestamp)", "$order": "day_start", "$limit": 1000,
    }
    get_json(C.MTA_HOURLY, session, params, C.RAW / "mta" / "subway_daily.json", timeout=900)


# ---------------------------------------------------------------- neighborhoods + income
def get_geography(session):
    download_file(C.MODZCTA_GEOJSON, C.RAW / "geo" / "MODZCTA_2010_WGS1984.geo.json", session)
    download_file(C.ZCTA_TO_MODZCTA, C.RAW / "geo" / "ZCTA-to-MODZCTA.csv", session, min_bytes=100)


def get_income(session):
    # Built by hand so the spaces in the geography name are sent as %20, the form the Census
    # API documents. B19013 = median household income, B01003 = total population.
    url = f"{C.ACS_API}?get=NAME,B19013_001E,B01003_001E&for=zip%20code%20tabulation%20area:*"
    if C.CENSUS_API_KEY:
        url += f"&key={C.CENSUS_API_KEY}"
    get_json(url, session, None, C.RAW / "census" / "acs_zcta_income.json")


# ---------------------------------------------------------------- main
def main(offline=False):
    ensure_dirs()
    if offline:
        log("Offline mode: using files already in data/raw (no downloads)")
        get_citibike(offline=True)
        return
    s = _session()
    get_citibike(s)
    log("EPA hourly PM2.5")
    get_epa(s)
    log("Weather (Open-Meteo)")
    get_weather(s)
    for label, fn in [("311 air-quality complaints", get_311), ("Subway ridership", get_subway),
                      ("Neighborhood boundaries", get_geography), ("Census income", get_income)]:
        log(label)
        try:
            fn(s)
        except Exception as e:  # optional sources must never stop the main analysis
            log(f"  skipped: {label} failed ({e}). The rest of the analysis still runs.")


if __name__ == "__main__":
    main()
