"""
Step 3: the context data. Each part is optional: if its raw file is missing, it is skipped
and the steps that need it say so instead of failing.

- 311 air-quality complaints per day (did people notice?)
- subway ridership per day (did people switch to the subway rather than stay home?)
- which neighborhood (modified ZIP code area) each Citi Bike station sits in
- median household income of each neighborhood (Census American Community Survey)
"""
import json

import numpy as np
import pandas as pd
from shapely import STRtree
from shapely.geometry import Point, shape

from . import config as C
from .utils import ensure_dirs, log, save_table


def borough_from_zip(z):
    """NYC ZIP codes map to boroughs by range."""
    try:
        z = int(str(z)[:5])
    except ValueError:
        return None
    if 10001 <= z <= 10299:
        return "Manhattan"
    if 10300 <= z <= 10399:
        return "Staten Island"
    if 10400 <= z <= 10499:
        return "Bronx"
    if 11200 <= z <= 11299:
        return "Brooklyn"
    if 11000 <= z <= 11199 or 11300 <= z <= 11699:
        return "Queens"
    return None


# ---------------------------------------------------------------- 311
def build_311():
    path = C.RAW / "nyc311" / "air_quality_complaints.json"
    totals_path = C.RAW / "nyc311" / "daily_totals.json"
    if not path.exists():
        log("  311: no raw file, skipping")
        return None
    df = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    if df.empty:
        log("  311: file is empty, skipping")
        return None
    # Socrata timestamps are NYC clock time with no zone attached ("floating" time).
    df["created"] = pd.to_datetime(df["created_date"], errors="coerce")
    df["date"] = df["created"].dt.normalize()
    df["descriptor"] = df.get("descriptor", pd.Series(index=df.index, dtype=str)).fillna("")
    df["smoke_related"] = df["descriptor"].str.contains("smoke", case=False)
    daily = (df.groupby("date").agg(air_quality_complaints=("unique_key", "count"),
                                    smoke_complaints=("smoke_related", "sum"))
             .reindex(pd.date_range(C.STUDY_START, C.STUDY_END, freq="D"), fill_value=0))
    daily.index.name = "date"
    if totals_path.exists():
        t = pd.DataFrame(json.loads(totals_path.read_text(encoding="utf-8")))
        t["date"] = pd.to_datetime(t["day_start"]).dt.normalize()
        t["all_311_requests"] = pd.to_numeric(t["n_requests"], errors="coerce")
        daily = daily.join(t.set_index("date")["all_311_requests"])
    daily = daily.reset_index()
    daily.to_parquet(C.PROCESSED / "complaints_daily.parquet", index=False)

    # Complaints by neighborhood, for the Tableau map.
    df["zip"] = df.get("incident_zip", pd.Series(index=df.index, dtype=str)).astype(str).str[:5]
    df.to_parquet(C.PROCESSED / "complaints_rows.parquet", index=False)
    top = df["descriptor"].value_counts().head(10).rename_axis("descriptor").reset_index(name="complaints")
    save_table(top, "complaints_top_descriptors")
    log(f"  311: {len(df):,} air-quality complaints, peak {int(daily['air_quality_complaints'].max())} in one day")
    return daily


# ---------------------------------------------------------------- subway
def build_subway():
    path = C.RAW / "mta" / "subway_daily.json"
    if not path.exists():
        log("  subway: no raw file, skipping")
        return None
    s = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    if s.empty:
        log("  subway: file is empty, skipping")
        return None
    s["date"] = pd.to_datetime(s["day_start"]).dt.normalize()
    s["subway_ridership"] = pd.to_numeric(s["ridership"], errors="coerce")
    s = s[["date", "subway_ridership"]].sort_values("date")
    s.to_parquet(C.PROCESSED / "subway_daily.parquet", index=False)
    log(f"  subway: {len(s)} days, median {s['subway_ridership'].median():,.0f} entries a day")
    return s


# ---------------------------------------------------------------- neighborhoods
def load_areas():
    path = C.RAW / "geo" / "MODZCTA_2010_WGS1984.geo.json"
    if not path.exists():
        return None
    g = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for f in g["features"]:
        geom = shape(f["geometry"])
        mod = str(f["properties"].get("MODZCTA"))
        if mod in ("99999", "None"):
            continue
        rows.append({"modzcta": mod, "label": f["properties"].get("label", mod), "geometry": geom})
    areas = pd.DataFrame(rows)
    areas["borough"] = areas["modzcta"].map(borough_from_zip)
    return areas


def build_stations_geo(areas):
    stations = pd.read_parquet(C.PROCESSED / "stations.parquet")
    pts = [Point(xy) for xy in zip(stations["lng"], stations["lat"])]
    tree = STRtree(list(areas["geometry"]))
    hit_pts, hit_areas = tree.query(pts, predicate="within")
    modz = pd.Series(index=range(len(pts)), dtype=object)
    modz.iloc[hit_pts] = areas["modzcta"].to_numpy()[hit_areas]
    # Stations on piers or right at the waterline can fall just outside every polygon:
    # give them the nearest area if it is within about 500 meters.
    lost = np.where(modz.isna())[0]
    if len(lost):
        near_pts, near_areas = tree.query_nearest([pts[i] for i in lost], max_distance=0.005)
        modz.iloc[lost[near_pts]] = areas["modzcta"].to_numpy()[near_areas]
    stations["modzcta"] = modz.to_numpy()
    stations["borough"] = stations["modzcta"].map(borough_from_zip)
    stations.to_parquet(C.PROCESSED / "stations_geo.parquet", index=False)
    log(f"  stations: {stations['modzcta'].notna().sum():,} of {len(stations):,} placed in a neighborhood")
    return stations


def build_income(areas):
    acs_path = C.RAW / "census" / "acs_zcta_income.json"
    xwalk_path = C.RAW / "geo" / "ZCTA-to-MODZCTA.csv"
    if not acs_path.exists() or not xwalk_path.exists():
        log("  income: no Census or crosswalk file, skipping")
        return None
    rows = json.loads(acs_path.read_text(encoding="utf-8"))
    acs = pd.DataFrame(rows[1:], columns=rows[0])
    acs = acs.rename(columns={"zip code tabulation area": "zcta", "B19013_001E": "median_income",
                              "B01003_001E": "population"})
    acs["median_income"] = pd.to_numeric(acs["median_income"], errors="coerce")
    acs["population"] = pd.to_numeric(acs["population"], errors="coerce")
    # The Census uses large negative numbers such as -666666666 for 'not available'.
    acs.loc[acs["median_income"] < 0, "median_income"] = np.nan
    xw = pd.read_csv(xwalk_path, dtype=str)
    merged = xw.merge(acs[["zcta", "median_income", "population"]], left_on="ZCTA", right_on="zcta", how="left")
    # A modified ZIP area can combine a few ZIP codes. Its income here is the population-
    # weighted average of their medians: a close approximation, not a true median.
    g = merged.dropna(subset=["median_income", "population"])
    inc = (g.assign(w=g["median_income"] * g["population"])
           .groupby("MODZCTA").agg(w=("w", "sum"), population=("population", "sum")))
    inc["median_income"] = inc["w"] / inc["population"]
    inc = inc.drop(columns="w").reset_index().rename(columns={"MODZCTA": "modzcta"})
    inc = inc.merge(areas[["modzcta", "label", "borough"]], on="modzcta", how="right")
    inc.to_parquet(C.PROCESSED / "area_income.parquet", index=False)
    log(f"  income: {inc['median_income'].notna().sum()} neighborhoods with a median income")
    return inc


def main():
    ensure_dirs()
    log("Context data")
    build_311()
    build_subway()
    areas = load_areas()
    if areas is None:
        log("  neighborhoods: no boundary file, skipping the neighborhood analysis")
        return
    areas[["modzcta", "label", "borough"]].to_parquet(C.PROCESSED / "areas.parquet", index=False)
    build_stations_geo(areas)
    build_income(areas)


if __name__ == "__main__":
    main()
