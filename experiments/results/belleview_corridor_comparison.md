# Controller comparison: belleview_corridor

E Belleview Ave corridor, Greenwood Village CO: 8 signals from Monaco St to DTC Blvd (OSM lanes, 2012 counts).

Mean over 3 seed(s) (each seed samples new routes from the counts). Delay is SUMO `timeLoss` per
completed trip. Unfinished = vehicles still in the network or waiting to enter 15 minutes after demand ends,
so compare delay together with vehicles served. Worst entry = the entry point whose vehicles wait longest.

## am_peak_2012

Weekday 7:00-9:00 AM, counts from 22 May 2012 at all 8 intersections.

| Controller | Mean delay (s/veh) | 95th pct delay (s) | Worst entry delay (s/veh) | Vehicles served | Unfinished | Mean queue (veh) | Teleports |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_time | 365.0 | 1475.2 | 770.3 | 16535 | 2446 | 684.9 | 135 |
| actuated | 287.7 | 1016.9 | 573.6 | 17932 | 1049 | 487.9 | 35 |
| max_pressure | 436.8 | 1651.0 | 1332.3 | 11320 | 7661 | 1096.3 | 735 |
| dqn | 234.0 | 778.5 | 592.2 | 17469 | 1512 | 366.3 | 164 |
| dqn_tuned_actuated | 334.3 | 1349.5 | 654.6 | 16780 | 2201 | 595.8 | 113 |

## pm_peak_2012

Weekday 4:00-6:00 PM, counts from 22 May 2012 at all 8 intersections.

| Controller | Mean delay (s/veh) | 95th pct delay (s) | Worst entry delay (s/veh) | Vehicles served | Unfinished | Mean queue (veh) | Teleports |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_time | 328.1 | 1271.5 | 968.5 | 19780 | 3181 | 830.9 | 96 |
| actuated | 277.3 | 928.2 | 692.2 | 20241 | 2720 | 723.1 | 127 |
| max_pressure | 406.0 | 1404.0 | 901.0 | 15279 | 7682 | 1204.3 | 616 |
| dqn | 307.1 | 994.0 | 866.3 | 18723 | 4238 | 674.9 | 375 |
| dqn_tuned_actuated | 273.9 | 954.9 | 811.8 | 20305 | 2656 | 743.0 | 119 |
