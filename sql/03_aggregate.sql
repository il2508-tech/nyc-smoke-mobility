-- Step 1e. Summaries the analysis uses. Everything after this works on these small tables,
-- not on the millions of trip rows.

-- Rides per clock hour, split by rider type and bike type.
CREATE OR REPLACE TABLE hourly_rides AS
SELECT
    start_hour                                         AS hour,
    member_casual,
    rideable_type,
    count(*)                                           AS rides,
    sum(duration_min)                                  AS total_minutes,
    sum(CASE WHEN is_round_trip THEN 1 ELSE 0 END)     AS round_trips
FROM trips_clean
GROUP BY ALL;

-- Trip length and round-trip share per day and rider type.
CREATE OR REPLACE TABLE daily_trip_stats AS
SELECT
    trip_day                                           AS day,
    member_casual,
    count(*)                                           AS rides,
    median(duration_min)                               AS median_minutes,
    avg(duration_min)                                  AS mean_minutes,
    avg(CASE WHEN is_round_trip THEN 1.0 ELSE 0.0 END) AS round_trip_share
FROM trips_clean
GROUP BY ALL;

-- Rides starting at each station each day (for the neighborhood analysis).
CREATE OR REPLACE TABLE station_daily AS
SELECT
    start_station_id                                   AS station_id,
    trip_day                                           AS day,
    member_casual,
    count(*)                                           AS rides
FROM trips_clean
WHERE start_station_id IS NOT NULL
GROUP BY ALL;

-- One row per station. E-bike trips record a GPS point that wobbles around the dock,
-- so we use the MEDIAN coordinate of all trips from that station.
CREATE OR REPLACE TABLE stations AS
SELECT
    start_station_id                                   AS station_id,
    mode(start_station_name)                           AS station_name,
    median(start_lat)                                  AS lat,
    median(start_lng)                                  AS lng,
    count(*)                                           AS total_rides
FROM trips_clean
WHERE start_station_id IS NOT NULL AND coords_ok
GROUP BY start_station_id;
