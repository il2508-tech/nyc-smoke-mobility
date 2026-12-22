# Who kept moving? NYC's wildfire-smoke days and Citi Bike

When Canadian wildfire smoke gave New York its worst air on record (June 6–8, 2023), Citi Bike trips fell **−21%** below what a normal-air day would predict (−27% to −15%), about **79,362** missing trips. Casual riders cut back **−26%**, members **−20%**: optional trips dropped first.

![Hourly trips vs. expected, June 3–11, 2023](outputs/figures/fig01_hourly_story.png)

## Question

Smoke is a sudden, citywide shock that nobody chose, so it works as a natural experiment. I asked:

1. How much did bike trips fall, compared with what that hour, weekday and weather normally bring?
2. Did trips fall more as the air quality index got worse (a dose-response)?
3. **Who** changed: casual riders vs. members, commute hours vs. other hours, e-bikes vs. classic bikes, richer vs. poorer neighborhoods?
4. Did people switch to the subway or stay home, and did they notice (311 complaints)?
5. Read as consumer behavior: which customer segments are most sensitive, and were skipped trips lost or just postponed?

## Background

The project builds on research about how people avoid bad air. Smog alerts in Southern California cut attendance at outdoor attractions ([Neidell 2009](https://econpapers.repec.org/RePEc:uwp:jhriss:v:44:y:2009:i2:p450-478)). During US wildfire smoke, wealthier neighborhoods stayed home more than lower-income ones ([Burke et al. 2022](https://nwfsc.forestry.oregonstate.edu/node/5792)). In Chengdu, more PM2.5 meant fewer bike-share trips, especially outside peak hours ([Liang et al. 2023](https://scholars.hkbu.edu.hk/en/publications/examining-the-causal-effects-of-air-pollution-on-dockless-bike-sh/)). Weather matters too: bike-share use rises with temperature up to about 26–28 °C and falls with rain ([Bean et al. 2021](https://trid.trb.org/View/1873201); [Heaney et al. 2019](https://tools.niehs.nih.gov/portfolio/index.cfm/portfolio/publicationDetail/id/3631814)), which is why the model controls for it.

## Data

| Source | What it gives | Rows used |
| --- | --- | --- |
| [Citi Bike trip data](https://citibikenyc.com/system-data) | Every trip: start/end time, stations, rider type, bike type | 10.5 million trips, May–July 2023 |
| [EPA AQS hourly PM2.5](https://aqs.epa.gov/aqsweb/airdata/download_files.html) | Hourly fine-particle readings at NYC monitors | citywide median, converted to the NowCast AQI people saw |
| [Open-Meteo historical weather](https://open-meteo.com/en/docs/historical-weather-api) | Hourly temperature, rain, wind, humidity (Central Park) | 2,208 hours |
| [NYC 311 requests](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9) | Air-quality complaints per day | May–July 2023 |
| [MTA subway ridership](https://data.ny.gov/Transportation/MTA-Subway-Hourly-Ridership-2020-2024/wujg-7c2s) | Subway entries per day | May–July 2023 |
| [Census ACS 5-year](https://www.census.gov/programs-surveys/acs) + [NYC MODZCTA](https://github.com/nychealth/coronavirus-data) | Median household income by ZIP-code area | 170+ areas |

## Method

- **Cleaning in SQL (DuckDB):** a documented funnel removes duplicates, unreadable timestamps, trips under 1 minute or over 3 hours, and trips outside the window. EPA times are in standard time all year, so I convert from GMT to avoid a one-hour misalignment in summer.
- **Counterfactual model:** a Poisson regression trained only on normal-air days predicts each hour's trips from hour-of-week, a smooth seasonal trend, temperature, rain, wind and holidays. Smoke days are compared with that prediction.
- **Uncertainty:** a paired, weekday-stratified bootstrap that also adds the day-to-day noise of normal days, so intervals answer "could a normal day have landed this far off?"
- **Dose-response:** the same controls plus the hour's AQI category, with standard errors clustered by day.

## Findings

- **Peak day:** on June 7 trips were −32% vs. normal.
- **Optional trips fell most:** casual riders −26% vs. members −20%, a gap of 6 percentage points. Commute hours −22% vs. other hours −20%.
- **E-bikes vs. classic bikes:** −7% vs. −30%.
- **Neighborhoods:** Neighborhoods at the 75th income percentile changed −26% on June 7, vs. −24% at the 25th.
- **Dose-response:** the drop grows category by category from Moderate to the worst AQI seen (figure 3).
- **Lost or postponed:** in the clean-air week after the smoke, casual trips ran −1.7% (95% interval −13% to +10%) vs. normal and member trips +1.8% (95% interval −4% to +8%); above zero would mean riders made up skipped trips. The most air-sensitive segment was classic bikes (−2.3% per doubling of PM2.5) (figures 8 and 9).

![Who changed](outputs/figures/fig04_who_changed.png)

## Checks

- **Placebo weeks:** running the identical method on ordinary Tuesday–Thursday stretches finds −12% to +6%, far from the smoke-week drop.
- **Specification checks:** no weather controls, different trend flexibility, a school-day control, a narrower training window, stricter cleaning; see `outputs/tables/robustness_specifications.csv`.
- **Planted-effect test:** `python run_all.py --synthetic` builds fake data with known effects and confirms the pipeline recovers them.

## Limitations

- One event, three days: a strong natural experiment, but a small number of independent days.
- The smoke came with news, official advisories and a no-school day (June 8), so the estimate is the total response to the smoke episode, not to particles alone.
- Neighborhood income describes areas, not riders.
- Citi Bike riders are not all New Yorkers; the subway and 311 add context, not a full picture.

## Run it

```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py --synthetic      # a few minutes, fake data, checks the pipeline
python run_all.py                  # real data, about 1 GB of downloads the first time
```

## Layout

```
run_all.py            one command for everything
sql/                  the trip cleaning and summaries, in DuckDB SQL
src/                  one script per step (s01 download ... s10 report), models.py, plotting.py
tests/                synthetic data with planted effects, unit checks
outputs/              figures, tables, Tableau files, results_summary.md
```
