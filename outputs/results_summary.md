# Results summary

*Real data. Generated 2026-12-23 05:23.*

## Data

| Cleaning step | Rows left | Removed |
| --- | --- | --- |
| Rows in the raw files | 10,564,263 | 0 |
| Remove repeated ride IDs | 10,564,263 | 0 |
| Remove unreadable start or end times | 10,564,263 | 0 |
| Keep trips that start 2023-05-01 to 2023-07-31 | 10,564,097 | 166 |
| Remove missing or unknown rider type | 10,564,097 | 0 |
| Remove trips under 1 minute (false starts, re-docks) | 10,564,079 | 18 |
| Remove trips over 180 minutes (lost bikes, logging errors) | 10,537,373 | 26,706 |

- Clean trips: 10,537,373 from 2,034 stations; 21% casual, 44% e-bike, 0.0% with no start station.

Smoke-affected days found in the air data (any hour at AQI 101 or worse):

| Date | Worst hourly AQI | Mean PM2.5 (µg/m³) |
| --- | --- | --- |
| 2023-06-05 | 106 | 6.9 |
| 2023-06-06 | 188 | 70.8 |
| 2023-06-07 | 305 | 135.3 |
| 2023-06-08 | 213 | 75.4 |
| 2023-06-17 | 137 | 20.5 |
| 2023-06-18 | 126 | 11.5 |
| 2023-06-29 | 138 | 32.4 |
| 2023-06-30 | 162 | 56.5 |
| 2023-07-01 | 123 | 29.8 |
| 2023-07-04 | 187 | 21.4 |
| 2023-07-05 | 195 | 30.4 |
| 2023-07-19 | 107 | 31.3 |

## Level 1: how big was the drop?

- **All riders, June 6–8:** −20.9% vs. normal (95% interval −27% to −15%), about 79,362 fewer trips than expected.

| Series | Actual trips | Expected | Change | 95% low | 95% high |
| --- | --- | --- | --- | --- | --- |
| All riders | 300,552 | 379,914 | −20.9% | −26.8% | −15.2% |
| Members | 254,135 | 317,427 | −19.9% | −25.4% | −14.0% |
| Casual riders | 46,417 | 62,618 | −25.9% | −33.5% | −17.6% |
| Classic bikes | 163,705 | 234,311 | −30.1% | −36.6% | −22.8% |
| E-bikes | 136,847 | 146,687 | −6.7% | −15.2% | +3.4% |

Every smoke-affected day, all riders:

| Date | Day | Worst AQI | Change | 95% low | 95% high |
| --- | --- | --- | --- | --- | --- |
| 2023-06-05 | Mon | 106 | −1.1% | −11.6% | +11.0% |
| 2023-06-06 | Tue | 188 | −7.9% | −18.2% | +2.5% |
| 2023-06-07 | Wed | 305 | −31.9% | −40.2% | −24.2% |
| 2023-06-08 | Thu | 213 | −21.6% | −29.8% | −12.4% |
| 2023-06-17 | Sat | 137 | −6.8% | −17.8% | +39.5% |
| 2023-06-18 | Sun | 126 | −5.3% | −16.8% | +43.4% |
| 2023-06-29 | Thu | 138 | −5.9% | −15.3% | +6.3% |
| 2023-06-30 | Fri | 162 | −13.8% | −23.2% | −3.3% |
| 2023-07-01 | Sat | 123 | −13.7% | −23.3% | +15.7% |
| 2023-07-04 | Tue | 187 | −22.4% | −32.5% | +29.3% |
| 2023-07-05 | Wed | 195 | −13.3% | −22.2% | −4.9% |
| 2023-07-19 | Wed | 107 | +6.2% | −5.0% | +16.2% |

Simple check (same weekday 1 and 2 weeks before and after):

| Date | Change | Compared with |
| --- | --- | --- |
| 2023-06-06 | −9.1% | May 23, May 30, Jun 13, Jun 20 |
| 2023-06-07 | −25.3% | May 24, May 31, Jun 21 |
| 2023-06-08 | −22.7% | May 25, Jun 01, Jun 15, Jun 22 |

- On normal days the model's daily total is typically off by 4.1%.

## Level 2: dose-response

| AQI category | Members | Casual | All | Hours | Days |
| --- | --- | --- | --- | --- | --- |
| Good | +0.0% | +0.0% | +0.0% | 1,628 | 83 |
| Moderate | +0.5% | −0.2% | +0.3% | 442 | 40 |
| Sensitive | −8.0% | −5.6% | −7.5% | 74 | 11 |
| Unhealthy | −12.6% | −8.3% | −11.7% | 52 | 6 |
| Very unhealthy | −39.6% | −52.3% | −42.0% | 11 | 2 |
| Hazardous | −27.0% | −43.7% | −30.2% | 1 | 1 |

- Each doubling of PM2.5: members −1.6%, casual −1.1%.

## Level 3: who changed?

| Group (June 6–8) | Change | 95% low | 95% high |
| --- | --- | --- | --- |
| Casual riders | −25.9% | −33.5% | −17.6% |
| Members | −19.9% | −25.4% | −14.0% |
| E-bikes | −6.7% | −15.2% | +3.4% |
| Classic bikes | −30.1% | −36.6% | −22.8% |
| Commute hours (all riders) | −22.4% | −28.3% | −17.0% |
| Other hours (all riders) | −19.7% | −25.7% | −14.0% |
| Members, commute hours | −21.4% | −27.2% | −15.3% |
| Members, other hours | −18.7% | −24.2% | −12.7% |
| Casual riders, commute hours | −28.9% | −36.6% | −20.6% |
| Casual riders, other hours | −24.0% | −31.7% | −15.4% |

| Paired difference | Points | 95% low | 95% high |
| --- | --- | --- | --- |
| Casual minus members | -5.9 | -14.5 | +0.2 |
| E-bikes minus classic bikes | +23.4 | +12.1 | +35.5 |
| Commute minus other hours (all riders) | -2.7 | -4.7 | -0.4 |
| Members: commute minus other hours | -2.7 | -4.5 | -0.6 |

Trip length and round trips on smoke days vs. comparison days:

| Date | Riders | Median min | Normal | Change | Round-trip share change (pts) |
| --- | --- | --- | --- | --- | --- |
| 2023-06-06 | member | 8.7 | 8.9 | −2% | -0.4 |
| 2023-06-06 | casual | 13.0 | 14.0 | −7% | -0.7 |
| 2023-06-07 | member | 7.8 | 8.8 | −11% | -0.1 |
| 2023-06-07 | casual | 11.4 | 13.5 | −16% | -0.6 |
| 2023-06-08 | member | 8.1 | 8.9 | −10% | +0.1 |
| 2023-06-08 | casual | 12.4 | 13.6 | −9% | +0.1 |

- **Neighborhoods (89 areas, peak day):** at the 25th-percentile income ($56,752) trips changed −24%; at the 75th ($145,934) −26%. Each doubling of income moves the log ratio by -0.028 (95% -0.054 to -0.002); with a member-share control -0.019.

| Borough | Peak-day trips | Normal | Change |
| --- | --- | --- | --- |
| Bronx | 3,999 | 5,185 | −23% |
| Brooklyn | 18,377 | 26,517 | −31% |
| Manhattan | 64,196 | 84,744 | −24% |
| Queens | 5,385 | 6,557 | −18% |

Bikes vs. subway (same-weekday comparison):

| Date | Citi Bike | Subway |
| --- | --- | --- |
| 2023-06-06 | −9% | +2% |
| 2023-06-07 | −25% | −5% |
| 2023-06-08 | −23% | −15% |

- 311 air-quality complaints peaked at 90 on 2023-07-12 (normal day: 36).

## Consumer-behavior lens

Lost or postponed? Clean-air days in the week after the smoke, vs. expected (above zero = pent-up demand), and the share of June 6–8 losses made up by 2023-06-16 (noisy):

| Segment | Week after | 95% low | 95% high | Lost June 6–8 | Made up | 95% low | 95% high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All riders | +1.2% | −5.2% | +8.0% | 74,507 | +14% | −51% | +147% |
| Members | +1.8% | −4.0% | +8.0% | 58,215 | +22% | −39% | +157% |
| Casual riders | −1.7% | −13.4% | +9.9% | 16,336 | −19% | −113% | +142% |

| Segment (June 6–8) | Change | 95% low | 95% high |
| --- | --- | --- | --- |
| All riders | −19.9% | −28.4% | −12.2% |
| Members | −18.6% | −26.7% | −11.3% |
| Casual riders | −26.0% | −39.5% | −14.4% |
| Round trips (leisure) | −26.9% | −39.6% | −15.5% |
| One-way trips | −19.6% | −28.1% | −12.0% |

- Round trips minus one-way trips: −7.3 points (95% −16.7 to +0.2).

Sensitivity (change in hourly trips per doubling of PM2.5):

| Segment | Per doubling | 95% low | 95% high |
| --- | --- | --- | --- |
| Classic bikes | −2.3% | −4.8% | +0.3% |
| Members | −1.6% | −3.4% | +0.3% |
| One-way trips | −1.4% | −3.4% | +0.5% |
| Round trips (leisure) | −1.1% | −3.5% | +1.2% |
| Casual riders | −1.1% | −3.6% | +1.5% |
| E-bikes | −0.4% | −1.8% | +1.1% |

Time of day on 2023-06-07:

| Riders | Part of day | Change | Mean AQI |
| --- | --- | --- | --- |
| member | Morning (6-10 am) | −9% | 156 |
| member | Midday (10 am-4 pm) | −20% | 223 |
| member | Evening (4-9 pm) | −42% | 241 |
| casual | Morning (6-10 am) | −16% | 156 |
| casual | Midday (10 am-4 pm) | −36% | 223 |
| casual | Evening (4-9 pm) | −58% | 241 |

## Robustness

- Placebo weeks (6): the method reports −11.6% to +6.5% for all riders on ordinary weeks.

| Specification | June 6–8 change | vs. main |
| --- | --- | --- |
| Main model | −20.9% | +0.0 pts |
| No weather controls | −16.5% | +4.4 pts |
| Stiffer seasonal trend (3 df) | −21.7% | -0.8 pts |
| Bendier seasonal trend (8 df) | −20.6% | +0.3 pts |
| Add a school-day control | −20.6% | +0.3 pts |
| Train only on the 4 weeks either side | −22.0% | -1.1 pts |
| June 6-7 only (drop the no-school June 8) | −20.5% | +0.4 pts |
| Stricter cleaning (trips up to 60 min) | −20.7% | +0.2 pts |
