# Controller comparison: belleview_quebec

E Belleview Ave & S Quebec St, Greenwood Village CO (OSM lanes, 2012 counts).

Mean over 3 seed(s). Delay is SUMO `timeLoss`: seconds lost against free-flow travel.
Lower is better for every column except vehicles served.

## am_peak_2012

Weekday 7:00-9:00 AM, 15-minute counts from 22 May 2012 (about 4,700 to 5,000 veh/h).

Webster plan: cycle 100 s, greens 18, 37, 9, 17 s.

| Controller | Mean delay (s/veh) | 95th pct delay (s) | Worst approach delay (s/veh) | Mean queue (veh) | Max queue (veh) | Vehicles served | Unfinished | Teleports |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_time | 40.6 | 87.8 | 80.8 | 39.1 | 111 | 9438 | 0 | 0 |
| actuated | 34.4 | 84.2 | 45.2 | 32.4 | 107 | 9438 | 0 | 0 |
| max_pressure | 23.3 | 58.1 | 56.8 | 18.1 | 58 | 9438 | 0 | 2 |
| dqn | 23.0 | 61.5 | 41.0 | 18.2 | 55 | 9438 | 0 | 0 |

## pm_peak_2012

Weekday 4:00-6:00 PM, 15-minute counts from 22 May 2012 (about 4,900 to 5,600 veh/h).

Webster plan: cycle 150 s, greens 21, 55, 24, 30 s.

| Controller | Mean delay (s/veh) | 95th pct delay (s) | Worst approach delay (s/veh) | Mean queue (veh) | Max queue (veh) | Vehicles served | Unfinished | Teleports |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_time | 88.6 | 394.6 | 182.7 | 95.9 | 191 | 10433 | 11 | 0 |
| actuated | 64.3 | 181.5 | 98.8 | 73.3 | 179 | 10443 | 0 | 0 |
| max_pressure | 113.6 | 355.4 | 241.3 | 103.6 | 197 | 10443 | 0 | 9 |
| dqn | 33.6 | 78.8 | 42.4 | 32.4 | 95 | 10443 | 0 | 2 |
