# Controller comparison

Mean over 3 seed(s). Delay is SUMO `timeLoss`: seconds lost against free-flow travel.
Lower is better for every column except vehicles served.

## balanced_offpeak

400 veh/h on every approach for an hour.

Webster plan: cycle 48 s, greens 11, 7, 11, 7 s.

| Controller | Mean delay (s/veh) | 95th pct delay (s) | Worst approach delay (s/veh) | Mean queue (veh) | Max queue (veh) | Vehicles served | Unfinished |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_time | 23.5 | 46.7 | 25.4 | 6.6 | 20 | 1574 | 0 |
| actuated | 21.2 | 43.4 | 21.9 | 5.7 | 19 | 1574 | 0 |
| max_pressure | 12.2 | 24.7 | 12.7 | 2.2 | 13 | 1574 | 0 |
| dqn | 11.6 | 23.6 | 12.2 | 2.0 | 10 | 1574 | 0 |

## ns_main_road

Main road N/S at 800 veh/h each way, side street E/W at 250.

Webster plan: cycle 55 s, greens 20, 7, 7, 7 s.

| Controller | Mean delay (s/veh) | 95th pct delay (s) | Worst approach delay (s/veh) | Mean queue (veh) | Max queue (veh) | Vehicles served | Unfinished |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_time | 23.9 | 48.7 | 33.1 | 8.4 | 29 | 2063 | 0 |
| actuated | 21.9 | 45.3 | 24.1 | 7.4 | 27 | 2063 | 0 |
| max_pressure | 13.6 | 28.5 | 14.5 | 3.2 | 17 | 2063 | 0 |
| dqn | 12.6 | 29.1 | 14.5 | 2.9 | 15 | 2063 | 0 |

## tidal_unbalanced

Morning-style tidal flow: heavy southbound and eastbound, light opposite.

Webster plan: cycle 70 s, greens 22, 7, 16, 7 s.

| Controller | Mean delay (s/veh) | 95th pct delay (s) | Worst approach delay (s/veh) | Mean queue (veh) | Max queue (veh) | Vehicles served | Unfinished |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_time | 26.2 | 54.7 | 29.2 | 9.2 | 27 | 1963 | 0 |
| actuated | 22.9 | 46.4 | 24.2 | 7.7 | 26 | 1963 | 0 |
| max_pressure | 13.5 | 27.2 | 14.4 | 3.2 | 14 | 1963 | 0 |
| dqn | 12.5 | 24.8 | 12.8 | 2.8 | 12 | 1963 | 0 |

## ew_surge

Balanced 400 veh/h, then a 20 minute surge to 900 veh/h on E/W (event traffic).

Webster plan: cycle 53 s, greens 10, 7, 15, 7 s.

| Controller | Mean delay (s/veh) | 95th pct delay (s) | Worst approach delay (s/veh) | Mean queue (veh) | Max queue (veh) | Vehicles served | Unfinished |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_time | 27.3 | 57.2 | 31.4 | 9.3 | 36 | 1907 | 0 |
| actuated | 22.3 | 46.1 | 23.5 | 7.1 | 30 | 1907 | 0 |
| max_pressure | 13.7 | 29.2 | 15.3 | 3.1 | 19 | 1907 | 0 |
| dqn | 12.9 | 26.5 | 14.3 | 2.8 | 17 | 1907 | 0 |
