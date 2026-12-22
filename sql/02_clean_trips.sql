-- Step 1b. Give every column its real type. TRY_CAST turns a value it cannot read into NULL
-- instead of crashing, and we count those NULLs in the cleaning funnel.
CREATE OR REPLACE TABLE trips_typed AS
SELECT
    trim(ride_id)                                    AS ride_id,
    CASE lower(trim(rideable_type))
        WHEN 'docked_bike' THEN 'classic_bike'       -- older label for the same pedal bike
        ELSE lower(trim(rideable_type))
    END                                              AS rideable_type,
    TRY_CAST(started_at AS TIMESTAMP)                AS started_at,
    TRY_CAST(ended_at   AS TIMESTAMP)                AS ended_at,
    NULLIF(trim(start_station_name), '')             AS start_station_name,
    NULLIF(trim(start_station_id), '')               AS start_station_id,
    NULLIF(trim(end_station_name), '')               AS end_station_name,
    NULLIF(trim(end_station_id), '')                 AS end_station_id,
    TRY_CAST(start_lat AS DOUBLE)                    AS start_lat,
    TRY_CAST(start_lng AS DOUBLE)                    AS start_lng,
    TRY_CAST(end_lat   AS DOUBLE)                    AS end_lat,
    TRY_CAST(end_lng   AS DOUBLE)                    AS end_lng,
    lower(trim(member_casual))                       AS member_casual,
    filename                                         AS source_file
FROM trips_raw;

-- Step 1c. FLAG problems instead of deleting rows right away, so each kind can be counted.
CREATE OR REPLACE TABLE trips_flagged AS
SELECT
    *,
    date_diff('millisecond', started_at, ended_at) / 60000.0                   AS duration_min,
    ROW_NUMBER() OVER (PARTITION BY ride_id ORDER BY source_file, started_at) > 1 AS is_duplicate,
    (started_at IS NULL OR ended_at IS NULL)                                   AS bad_timestamp,
    (started_at < TIMESTAMP '{start}' OR started_at >= TIMESTAMP '{end_exclusive}') AS outside_window,
    (member_casual IS NULL OR member_casual NOT IN ('member', 'casual'))       AS unknown_rider_type
FROM trips_typed;
