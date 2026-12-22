-- Step 1a. Load every monthly CSV as plain text.
-- We do not let DuckDB guess column types: a guess can silently turn a bad value into NULL,
-- or a station ID like "5329.03" into a number. We cast each column ourselves in 02.
CREATE OR REPLACE TABLE trips_raw AS
SELECT *
FROM read_csv('{csv_glob}',
              all_varchar = true,
              header = true,
              union_by_name = true,
              filename = true);
