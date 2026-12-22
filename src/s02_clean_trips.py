"""
Step 1: clean the Citi Bike trips with SQL (DuckDB) and build the summary tables.

DuckDB is a database that runs inside Python and reads CSV files directly, so ~10 million
rows never have to fit in a pandas DataFrame. The SQL lives in sql/ so you can read it on
its own; this script runs it in order and records how many rows each cleaning rule removes
(the "data funnel").
"""
import duckdb
import pandas as pd

from . import config as C
from .utils import ensure_dirs, log, save_table

SQL_DIR = C.ROOT / "sql"


def run_sql_file(con, name, **fmt):
    sql = (SQL_DIR / name).read_text(encoding="utf-8").format(**fmt)
    for statement in [s.strip() for s in sql.split(";") if s.strip()]:
        con.execute(statement)


def main():
    ensure_dirs()
    csv_dir = C.RAW / "citibike" / "csv"
    files = sorted(csv_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSVs in {csv_dir}. Run the download step first.")
    log(f"Loading {len(files)} Citi Bike CSV files into DuckDB")

    C.DB_PATH.unlink(missing_ok=True)
    con = duckdb.connect(str(C.DB_PATH))

    end_exclusive = (pd.Timestamp(C.STUDY_END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    run_sql_file(con, "01_load_raw.sql", csv_glob=(csv_dir / "*.csv").as_posix())
    run_sql_file(con, "02_clean_trips.sql", start=C.STUDY_START, end_exclusive=end_exclusive)

    # ------------------------------------------------------------ the data funnel
    # Each rule is applied on top of the ones before it, so the drop on each line is the
    # number of rows that rule removed and no earlier rule had already caught.
    rules = [
        ("Rows in the raw files", "TRUE"),
        ("Remove repeated ride IDs", "NOT is_duplicate"),
        ("Remove unreadable start or end times", "NOT bad_timestamp"),
        (f"Keep trips that start {C.STUDY_START} to {C.STUDY_END}", "NOT outside_window"),
        ("Remove missing or unknown rider type", "NOT unknown_rider_type"),
        (f"Remove trips under {C.MIN_TRIP_MINUTES:g} minute (false starts, re-docks)",
         f"duration_min >= {C.MIN_TRIP_MINUTES}"),
        (f"Remove trips over {C.MAX_TRIP_MINUTES:g} minutes (lost bikes, logging errors)",
         f"duration_min <= {C.MAX_TRIP_MINUTES}"),
    ]
    conditions, funnel = [], []
    for label, cond in rules:
        conditions.append(f"COALESCE({cond}, false)")
        n = con.execute(f"SELECT count(*) FROM trips_flagged WHERE {' AND '.join(conditions)}").fetchone()[0]
        funnel.append({"step": label, "rows_left": n})
    funnel = pd.DataFrame(funnel)
    funnel["rows_removed"] = (funnel["rows_left"].shift(1) - funnel["rows_left"]).fillna(0).astype(int)
    funnel["share_removed"] = funnel["rows_removed"] / funnel["rows_left"].iloc[0]
    save_table(funnel, "cleaning_funnel")
    for _, r in funnel.iterrows():
        log(f"  {r['step']:<70} {r['rows_left']:>12,}  (-{r['rows_removed']:,})")

    b = C.NYC_BBOX
    con.execute(f"""
        CREATE OR REPLACE TABLE trips_clean AS
        SELECT
            ride_id, rideable_type, started_at, ended_at,
            start_station_id, start_station_name, end_station_id,
            start_lat, start_lng, member_casual, duration_min,
            date_trunc('hour', started_at)                         AS start_hour,
            CAST(started_at AS DATE)                               AS trip_day,
            COALESCE(start_station_id = end_station_id, false)     AS is_round_trip,
            COALESCE(start_lat BETWEEN {b['lat_min']} AND {b['lat_max']}
                     AND start_lng BETWEEN {b['lng_min']} AND {b['lng_max']}, false) AS coords_ok
        FROM trips_flagged
        WHERE {' AND '.join(conditions)}
    """)

    # ------------------------------------------------------------ quality notes
    quality = con.execute("""
        SELECT
            count(*)                                                        AS clean_trips,
            avg(CASE WHEN start_station_id IS NULL THEN 1.0 ELSE 0.0 END)   AS share_no_start_station,
            avg(CASE WHEN NOT coords_ok THEN 1.0 ELSE 0.0 END)              AS share_bad_coordinates,
            avg(CASE WHEN rideable_type = 'electric_bike' THEN 1.0 ELSE 0.0 END) AS share_ebike,
            avg(CASE WHEN member_casual = 'casual' THEN 1.0 ELSE 0.0 END)   AS share_casual,
            count(DISTINCT start_station_id)                                AS stations
        FROM trips_clean
    """).df()
    save_table(quality, "trip_quality")
    by_file = con.execute("""
        SELECT regexp_extract(source_file, '[^/\\\\]+$') AS file,
               count(*) AS rows,
               sum(CASE WHEN bad_timestamp THEN 1 ELSE 0 END) AS unreadable_times
        FROM trips_flagged GROUP BY 1 ORDER BY 1
    """).df()
    save_table(by_file, "rows_by_source_file")

    # The big intermediate tables are no longer needed; dropping them keeps the file small.
    for t in ["trips_raw", "trips_typed", "trips_flagged"]:
        con.execute(f"DROP TABLE {t}")

    log("Building hourly, daily and station summaries")
    run_sql_file(con, "03_aggregate.sql")
    for t in ["hourly_rides", "daily_trip_stats", "station_daily", "stations"]:
        df = con.execute(f"SELECT * FROM {t}").df()
        df.to_parquet(C.PROCESSED / f"{t}.parquet", index=False)
        log(f"  {t}: {len(df):,} rows")
    con.execute("CHECKPOINT")
    con.close()


if __name__ == "__main__":
    main()
