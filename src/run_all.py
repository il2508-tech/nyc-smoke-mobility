"""
Run the whole project, start to finish.

    python run_all.py                 # real data (downloads it the first time)
    python run_all.py --synthetic     # fake test data with known effects planted in it
    python run_all.py --from level1   # start from a later step (earlier outputs must exist)
    python run_all.py --reps 1000     # more bootstrap repetitions for final numbers

Outputs go to outputs/ (or outputs_synthetic/ for the test run).
"""
import argparse
import os
import sys
import time
from pathlib import Path

STEPS = ["download", "clean", "air", "context", "panel", "level1", "level2", "level3", "robustness", "consumer", "report"]

MANUAL_DOWNLOAD_HELP = """
A required download failed (see the error below). Check your internet connection and run again:
files you already have are not downloaded twice. If a site keeps failing, download by hand and
put the files here, then rerun `python run_all.py`:

  Citi Bike 2023 archive  https://s3.amazonaws.com/tripdata/2023-citibike-tripdata.zip
                          -> {raw}/citibike/2023-citibike-tripdata.zip
  EPA hourly PM2.5        https://aqs.epa.gov/aqsweb/airdata/hourly_88101_2023.zip
                          -> {raw}/epa/hourly_88101_2023.zip
  Weather (backup)        https://www.ncei.noaa.gov/data/global-hourly/access/2023/72505394728.csv
                          -> {raw}/weather/noaa_central_park_2023.csv
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synthetic", action="store_true", help="run on generated test data")
    p.add_argument("--from", dest="start", choices=STEPS, default="download", help="first step to run")
    p.add_argument("--only", choices=STEPS, help="run just one step")
    p.add_argument("--reps", type=int, help="bootstrap repetitions (default 300)")
    args = p.parse_args()

    # These must be set BEFORE the project modules are imported, because config reads them.
    os.environ["SMOKE_SYNTHETIC"] = "1" if args.synthetic else "0"
    if args.reps:
        os.environ["SMOKE_BOOTSTRAP"] = str(args.reps)
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    from src import (s01_download, s02_clean_trips, s03_air_weather, s04_context, s05_panel, s06_level1_drop,
                     s07_level2_dose, s08_level3_who, s09_robustness, s10_report,
                     s11_consumer)
    from src import config as C
    from src.utils import log

    if args.synthetic and not (C.RAW / "_synthetic_truth.json").exists():
        from tests import make_synthetic_data
        make_synthetic_data.main()

    runners = {
        "download": lambda: s01_download.main(offline=args.synthetic),
        "clean": s02_clean_trips.main,
        "air": s03_air_weather.main,
        "context": s04_context.main,
        "panel": s05_panel.main,
        "level1": s06_level1_drop.main,
        "level2": s07_level2_dose.main,
        "level3": s08_level3_who.main,
        "robustness": s09_robustness.main,
        "consumer": s11_consumer.main,
        "report": s10_report.main,
    }
    todo = [args.only] if args.only else STEPS[STEPS.index(args.start):]
    t_all = time.time()
    for step in todo:
        t0 = time.time()
        log(f"===== {step} =====")
        try:
            runners[step]()
        except Exception:
            if step == "download":
                print(MANUAL_DOWNLOAD_HELP.format(raw=C.RAW), file=sys.stderr)
            raise
        log(f"      {step} done in {time.time() - t0:,.0f} s")
    log(f"All done in {(time.time() - t_all) / 60:,.1f} min. See {C.OUT}")


if __name__ == "__main__":
    main()
