# Who kept riding? Citi Bike during NYC's 2023 wildfire smoke

In June 2023, smoke from Canadian wildfires gave New York City its worst air quality on record. On June 7 the sky turned orange and the air quality index (AQI) passed 300, the "hazardous" level. I wanted to know how that changed the way people moved around the city, and whether some groups pulled back more than others.

To find out, I combined 10.5 million Citi Bike trips from May to July 2023 with hourly air-quality readings from EPA monitors, weather, subway ridership, 311 complaints and Census neighborhood income. Then I built a model of what ridership should have looked like with normal air, and compared it with what actually happened.

![Hourly trips vs. expected during the smoke](outputs/figures/fig01_hourly_story.png)

## What I found

### Riding fell by about a fifth

Over June 6–8, Citi Bike trips were 21% below what normal air would predict (95% interval: 15% to 27%). That's about 74,500 fewer trips. June 7 was the worst day, at 32% below normal.

### People reacted to a threshold, not a gradual change

In "Moderate" air, riding didn't change at all. Once the AQI reached "Unhealthy" and above, it dropped sharply. In the 11 hours of "Very unhealthy" air, member trips fell 40% and casual trips 52%. When I modeled pollution as a smooth slope instead (the change each time PM2.5 doubles), no group showed a clear effect.

My read is that people responded to a visible signal, like an orange sky or a red number on a weather app, more than to the pollution level itself. In psychology this is called salience: risks we can see get a bigger reaction than risks we can't.

![Change in trips by AQI category](outputs/figures/fig03_dose_response.png)

### Classic bikes dropped much more than e-bikes

Classic-bike trips fell 30%, while e-bike trips fell only 7% (gap: 23 points, 95% interval 12 to 36). Pedaling hard in smoke means breathing hard, and an e-bike takes most of that effort away. Supply probably plays a part too. E-bikes are capped at 20% of the fleet and often run out on normal days, so the ones available still got used even with fewer riders around.

### Most other groups reacted about the same

- Casual riders cut back 26% and members 20%, but that 6-point gap could be noise (95% interval: 0 to 14 points).
- On June 7, richer and poorer neighborhoods dropped about equally: 26% at the 75th percentile of income ($146k) and 24% at the 25th ($57k).
- Commute hours fell slightly more than other hours (22% vs. 20%), maybe because some commuters worked from home.

### The lost trips didn't come back

Ridership in the clean-air week after the smoke was back to normal, with no clear catch-up (+1%, 95% interval: −5% to +8%). One event can only rule out a big rebound, but the skipped trips look lost rather than postponed.

### Bikes were hit harder than the subway

On June 7, bike trips fell 25% and subway entries only 5%, compared with the same weekday a week or two before and after. Taking the train keeps you out of the smoke.

### 311 barely noticed

Air-quality complaints to 311 peaked at 47 on a smoke day, against 36 on a normal day. The busiest day of the summer was July 12, nowhere near the smoke. It seems people don't report a problem the whole city can already see.

## Checking the results

I ran the same method on six ordinary Tuesday–Thursday stretches with clean air, as fake "smoke weeks." They came out between −12% and +7%, so the real −21% stands well outside normal week-to-week noise.

I also tried different model choices: a stiffer or bendier seasonal trend, a school-day control, training only on the four weeks around the event, dropping June 8, and stricter cleaning. All of them gave drops between 20.5% and 22%. Leaving out weather shrinks the drop to 16.5%. Smoke days were cooler because the smoke blocked the sun, and cooler days usually bring more riders, so a model without weather understates the effect.

Before touching the real data, I tested the pipeline on fake trip data with known effects built in, to make sure it recovered them (`tests/make_synthetic_data.py`). As a final sanity check, the raw files hold 10,564,263 trips for May–July, which matches NYC DOT's published monthly counts.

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

1. Cleaning is done in SQL (DuckDB), and every removal step is counted. Out of 10,564,263 raw trips, I dropped trips outside the study window, under 1 minute (false starts) or over 3 hours (lost bikes, logging errors), leaving 10,537,373.
2. EPA's "local time" ignores daylight saving, so joining on it puts every pollution reading an hour off. I converted from the GMT columns instead.
3. A Poisson regression trained only on clean-air days predicts trips for each hour from the hour of the week, a smooth seasonal trend, weather and holidays. The gap between actual and predicted trips on smoke days is the smoke's effect.
4. The 95% intervals come from a bootstrap: re-running the model 300 times on resampled days.
5. Adding AQI categories to the same model shows how trips change at each level of air quality.
6. Separate models for members, casual riders, e-bikes and classic bikes, plus a weighted regression of each ZIP code's drop on its median income.

## Limitations

- There's only one event. Millions of trips, but just three smoke days, so single-day numbers and the rarest AQI levels (one hour of "Hazardous" air) are uncertain.
- The smoke came bundled with news coverage, official warnings, canceled events and a school closure on June 8. The estimate covers the whole episode, not pollution alone.
- Citi Bike stations are concentrated in Manhattan and nearby Brooklyn and Queens, so the neighborhood comparison leaves out much of the city.
- The income result describes neighborhoods, not individual riders.
- One ordinary day, May 20, came in 41% below the model's prediction, more than any smoke day. Something the model doesn't know about happened that day, maybe a storm it underestimated or a system outage. July 4–5 were also flagged as polluted, from fireworks rather than wildfire smoke.

## How I built this

I used AI coding assistants to help write and debug the code and to review my analysis. The question and the behavioral angle came from my own coursework: I'd built a PM2.5 dashboard for a data science class and wanted to look at how people respond to bad air. I ran the pipeline, checked the results against official counts, and decided what the numbers do and don't support.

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
