"""
Project settings in one place.

Every script imports from here. To change the study window, the event dates,
a cleaning threshold or a source URL, change it here and nowhere else.
"""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]

# run_all.py --synthetic sets this, so fake test files never mix with real data.
SYNTHETIC = os.environ.get("SMOKE_SYNTHETIC", "0") == "1"

DATA = ROOT / ("data_synthetic" if SYNTHETIC else "data")
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
OUT = ROOT / ("outputs_synthetic" if SYNTHETIC else "outputs")
FIG = OUT / "figures"
TAB = OUT / "tables"
TABLEAU = OUT / "tableau"
DB_PATH = INTERIM / "citibike.duckdb"

# ---------------------------------------------------------------- study window
STUDY_START = "2023-05-01"          # first day, inclusive
STUDY_END = "2023-07-31"            # last day, inclusive
MONTHS = ["202305", "202306", "202307"]
TIMEZONE = "America/New_York"

# ---------------------------------------------------------------- the event
# Smoke-affected days are DETECTED from the air data (SMOKE_AQI_THRESHOLD below).
# These dates are only used for labels, the peak-day map and the "main event" total.
MAIN_EVENT_DAYS = ["2023-06-06", "2023-06-07", "2023-06-08"]
PEAK_DAY = "2023-06-07"
# A day counts as smoke-affected if any hour's NowCast AQI reached 101
# ("Unhealthy for Sensitive Groups" or worse).
SMOKE_AQI_THRESHOLD = 101

# ---------------------------------------------------------------- calendar
HOLIDAYS = ["2023-05-29", "2023-06-19", "2023-07-04"]  # Memorial Day, Juneteenth, July 4
SCHOOL_LAST_DAY = "2023-06-27"      # last day of NYC public school in 2022-23
# Weekdays with no in-person school: holidays, Chancellor's Day (June 8) and the
# remote day the city called because of the smoke (June 9).
NO_IN_PERSON_SCHOOL = ["2023-05-29", "2023-06-08", "2023-06-09", "2023-06-19"]

# ---------------------------------------------------------------- cleaning
MIN_TRIP_MINUTES = 1.0              # shorter = a false start or a re-dock, not a trip
MAX_TRIP_MINUTES = 180.0            # longer = a lost bike or a logging error
NYC_BBOX = dict(lat_min=40.45, lat_max=40.95, lng_min=-74.30, lng_max=-73.65)
MIN_SITES_PER_HOUR = 3              # citywide PM2.5 needs at least this many monitors
PM_MAX_PLAUSIBLE = 1000.0           # micrograms per cubic meter; higher = instrument error
MAX_GAP_HOURS = 3                   # fill PM2.5 gaps up to this long by interpolation

# ---------------------------------------------------------------- comparisons
COMPARE_WEEKS = (-2, -1, 1, 2)      # same weekday, 1 and 2 weeks before and after
RAINY_DAY_INCHES = 0.10             # skip comparison days with more daytime rain than this

# ---------------------------------------------------------------- models
COMMUTE_HOURS = (7, 8, 9, 16, 17, 18)  # weekday hours counted as commute hours
SPLINE_DF = 5                       # flexibility of the slow seasonal trend
BOOTSTRAP_REPS = int(os.environ.get("SMOKE_BOOTSTRAP", "300"))
RANDOM_SEED = 2023
SERIES = ["all", "member", "casual", "classic_bike", "electric_bike"]
SERIES_LABELS = {
    "all": "All riders",
    "member": "Members",
    "casual": "Casual riders",
    "classic_bike": "Classic bikes",
    "electric_bike": "E-bikes",
    "round_trip": "Round trips (leisure)",
    "one_way": "One-way trips",
}

# ---------------------------------------------------------------- consumer-behavior lens (s11)
REBOUND_END = "2023-06-16"          # event + the week after: were lost trips made up later?
CONSUMER_SERIES = ["all", "member", "casual", "round_trip", "one_way"]
CONSUMER_REPS = int(os.environ.get("SMOKE_CONSUMER_BOOTSTRAP", "150"))
DAY_PARTS = {"Morning (6-10 am)": range(6, 10), "Midday (10 am-4 pm)": range(10, 16),
             "Evening (4-9 pm)": range(16, 21)}

# ---------------------------------------------------------------- sources
CITIBIKE_YEAR_ZIP = "https://s3.amazonaws.com/tripdata/2023-citibike-tripdata.zip"
EPA_HOURLY = {
    "88101": "https://aqs.epa.gov/aqsweb/airdata/hourly_88101_2023.zip",  # regulatory monitors
    "88502": "https://aqs.epa.gov/aqsweb/airdata/hourly_88502_2023.zip",  # other continuous monitors
}
OPEN_METEO = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_POINT = dict(latitude=40.7812, longitude=-73.9665)  # Central Park
# Backup weather source: NOAA hourly observations (Integrated Surface Database). Used when
# Open-Meteo cannot be reached. Central Park first (station 725053-94728), then LaGuardia
# Airport (725030-14732) if Central Park's file is unavailable. Each comes from NOAA's copy
# on Amazon's open-data servers first, then from NOAA's own site.
NOAA_ISD_URLS = [
    "https://noaa-global-hourly-pds.s3.amazonaws.com/2023/72505394728.csv",
    "https://www.ncei.noaa.gov/data/global-hourly/access/2023/72505394728.csv",
    "https://noaa-global-hourly-pds.s3.amazonaws.com/2023/72503014732.csv",
    "https://www.ncei.noaa.gov/data/global-hourly/access/2023/72503014732.csv",
]
NYC311 = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
MTA_HOURLY = "https://data.ny.gov/resource/wujg-7c2s.json"
MODZCTA_GEOJSON = ("https://raw.githubusercontent.com/nychealth/coronavirus-data/master/"
                   "Geography-resources/MODZCTA_2010_WGS1984.geo.json")
ZCTA_TO_MODZCTA = ("https://raw.githubusercontent.com/nychealth/coronavirus-data/master/"
                   "Geography-resources/ZCTA-to-MODZCTA.csv")
ACS_API = "https://api.census.gov/data/2022/acs/acs5"

# Optional keys. Everything works without them; they only raise rate limits.
SOCRATA_APP_TOKEN = os.environ.get("SOCRATA_APP_TOKEN")
CENSUS_API_KEY = os.environ.get("CENSUS_API_KEY")
