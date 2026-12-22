# Who kept riding? Citi Bike during NYC's 2023 wildfire smoke

In June 2023, smoke from Canadian wildfires gave New York City its worst air quality on record. On June 7 the sky turned orange and the air quality index (AQI) passed 300, the "hazardous" level. I wanted to know how that changed the way people moved around the city, and whether some groups pulled back more than others.

To find out, I combined 10.5 million Citi Bike trips from May to July 2023 with hourly air-quality readings from EPA monitors, weather, subway ridership, 311 complaints and Census neighborhood income. Then I built a model of what ridership should have looked like with normal air, and compared it with what actually happened.

![Hourly trips vs. expected during the smoke](outputs/figures/fig01_hourly_story.png)

## What I found

**Riding fell by about a fifth.** Over June 6–8, Citi Bike trips were 21% below what normal air would predict (95% interval: 15% to 27%), about 74,500 fewer trips. On June 7, the worst day, trips were 32% below normal.

**People didn't ease off gradually. They stopped once the air looked dangerous.** When the AQI was "Moderate," riding didn't change at all. Once it reached "Unhealthy" and above, it dropped sharply: in the 11 hours of "Very unhealthy" air, member trips fell 40% and casual trips 52%. Measured as a smooth slope (the change each time pollution doubles), no group showed a clear effect. Taken together, that suggests people responded to a visible signal, like an orange sky or a red number on a weather app, more than to the pollution level itself. Psychologists call this salience: risks we can see and name get a bigger reaction than risks we can't.

![Change in trips by AQI category](outputs/figures/fig03_dose_response.png)

**Effort mattered more than who the rider was.** Classic-bike trips fell 30%, but e-bike trips fell only 7%, a gap of 23 points (95% interval: 12 to 36). Pedaling hard in smoky air means breathing hard, and an e-bike takes most of that effort away. Part of the gap may also come from supply: e-bikes are capped at 20% of the fleet and often run out on normal days, so even with fewer riders, the e-bikes that were available still got used.

**Most other groups reacted about the same.**
- Casual riders cut back 26% and members 20%, but the 6-point gap could be noise (95% interval: 0 to 14 points).
- Richer and poorer neighborhoods dropped about equally on June 7: 26% in areas at the 75th percentile of income ($146k) and 24% at the 25th percentile ($57k).
- Commute hours fell slightly more than other hours (22% vs. 20%). Some commuters may have worked from home.

**The lost trips didn't come back.** In the clean-air week after the smoke, ridership returned to normal with no clear catch-up (+1%, 95% interval: −5% to +8%). With a single event, this check can only rule out a large rebound, but the skipped trips look lost rather than postponed.

**Bikes were hit harder than the subway.** On June 7, bike trips fell 25% while subway entries fell only 5%, compared with the same weekday a week or two before and after. Underground trains keep riders out of the smoke.

**311 barely noticed.** Air-quality complaints to 311 peaked at 47 on a smoke day, against 36 on a normal day. The busiest day of the summer was July 12, nowhere near the smoke. People don't seem to report a problem the whole city can see.

## How I know it's not noise

- **Fake smoke weeks.** I ran the same method on six ordinary Tuesday–Thursday stretches with clean air. They came out between −12% and +7%. The real smoke week, at −21%, sits well outside that range.
- **Different model choices.** Changing the seasonal trend, adding a school-day control, training only on the four weeks around the event, dropping June 8, or cleaning more strictly all gave drops between 20.5% and 22%.
- **Weather matters.** Without weather controls, the drop shrinks to 16.5%. Smoke days were cooler (the smoke blocked the sun), and cooler days usually bring more riders, so ignoring weather understates the effect.
- **Testing on data with known answers.** Before using real data, I generated fake trip data with effects planted in it and checked that the pipeline recovered them. The test script is in `tests/`.
- **Sanity checks against official numbers.** The raw files hold 10,564,263 trips for May–July, which matches NYC DOT's published monthly counts.

![Fake smoke weeks vs. the real one](outputs/figures/fig07_placebo_check.png)

## Data

| Source | What it gives | Used for |
| --- | --- | --- |
| [Citi Bike trip data](https://citibikenyc.com/system-data) | Every trip: start and end time, station, rider type, bike type | Ridership by hour, group and station |
| [EPA AQS hourly data](https://aqs.epa.gov/aqsweb/airdata/download_files.html) | Hourly PM2.5 from 12 NYC monitors | Citywide air quality and the AQI people saw (NowCast) |
| [Open-Meteo](https://open-meteo.com/) (backup: [NOAA Central Park station](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database)) | Hourly temperature, humidity, rain, wind | Weather controls |
| [MTA subway ridership](https://data.ny.gov/) | Hourly entries by station | Bike vs. subway comparison |
| [NYC 311](https://data.cityofnewyork.us/) | Air-quality complaints | Whether people reported the smoke |
| [Census ACS 2018–2022](https://www.census.gov/programs-surveys/acs) | Median household income by ZIP code | Neighborhood income comparison |

## Method

1. **Cleaning (SQL in DuckDB).** Every removal step is counted. Out of 10,564,263 raw trips, I dropped trips outside the study window, under 1 minute (false starts) or over 3 hours (lost bikes, logging errors), leaving 10,537,373.
2. **Time zones.** EPA's "local time" ignores daylight saving, so joining on it puts every pollution reading an hour off. I converted from the GMT columns instead.
3. **What normal looks like.** A Poisson regression trained only on clean-air days predicts trips for each hour from the hour of the week, a smooth seasonal trend, weather and holidays. The gap between actual and predicted trips on smoke days is the smoke's effect.
4. **Uncertainty.** A bootstrap (re-running the model 300 times on resampled days) gives the 95% intervals.
5. **Dose-response.** The same model, with AQI categories added, shows how trips change at each level of air quality.
6. **Groups and neighborhoods.** Separate models for members, casual riders, e-bikes and classic bikes, plus a weighted regression of each ZIP code's drop on its median income.

## Limitations

- **One event.** There are millions of trips but only three smoke days, so single-day numbers and the rarest AQI levels (just 1 hour of "Hazardous" air) are uncertain.
- **A bundled shock.** The smoke came with news coverage, official warnings, canceled events and a school closure on June 8. The estimate covers the whole episode, not pollution alone.
- **Citi Bike riders aren't all New Yorkers.** Stations are concentrated in Manhattan and nearby Brooklyn and Queens, so the neighborhood comparison leaves out much of the city.
- **Areas, not people.** The income result describes neighborhoods, not individual riders.
- **Unexplained outliers.** One ordinary day, May 20, came in 41% below the model's prediction, more than any smoke day. Something the model doesn't know about (a storm it underestimated, a system outage) happened that day. July 4–5 were also flagged as polluted, from fireworks rather than wildfire smoke.

## Run it yourself

```
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m tests.test_core          # unit checks, a few seconds
python run_all.py --synthetic      # fake data with planted effects, about 2 minutes
python run_all.py                  # real data; downloads about 1 GB the first time
```

The Census income step needs a free API key from [api.census.gov](https://api.census.gov/data/key_signup.html). Set it with `export CENSUS_API_KEY=your_key` before running. Without a key, everything except the neighborhood comparison still runs.

Results land in `outputs/`: figures, tables, Tableau-ready files and `results_summary.md` with every number.

## Layout

```
run_all.py            runs every step in order
sql/                  trip cleaning and summaries (DuckDB SQL)
src/                  one script per step, plus models.py and plotting.py
tests/                synthetic data with planted effects, unit checks
outputs/              figures, tables, Tableau files, results summary
```
