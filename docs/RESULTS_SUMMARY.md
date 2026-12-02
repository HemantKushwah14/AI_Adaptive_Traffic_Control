# Results summary

Generated 2026-12-01T10:36:41 from files produced by your own runs. Nothing in this file is hand-written or pre-filled.

## Vehicle dataset (converted UA-DETRAC subset)

- Classes found in the annotations: {'car': 323216, 'van': 34625, 'bus': 37558, 'others': 5607}
- Training classes: ['car', 'van', 'bus', 'others'] (merges: {})
- Split by sequence (seed 42): train: 21 seq., val: 4 seq., test: 5 seq.
- train: 2805 images, instances {'car': 24611, 'van': 2508, 'bus': 2312, 'others': 365}
- val: 419 images, instances {'car': 2544, 'bus': 721, 'van': 218, 'others': 20}
- test: 710 images, instances {'car': 5906, 'van': 826, 'others': 179, 'bus': 753}

## Vehicle detector (Colab, test split)

_Not available: vehicle_detector_test_metrics.json (output of the Colab notebook, held-out TEST split). Create it with_ `copy vehicle_detector_test_metrics.json from Google Drive into outputs\vision\`

## Ambulance detector (Colab, test split)

- Split: test | epochs 50 | image size 640
- mAP@50: 0.357 | mAP@50-95: 0.203 | precision: 0.450 | recall: 0.310
- Caveat: Valid only for data similar to the training set; see Part 6 limitations.

## DQN training

- Episodes completed: 60 | stored transitions: 5392 | learning steps: 4893
- Best validation average waiting time (validation seeds): 20.689730222458927
- Fixed-time on the same validation seeds: 27.73964009176943
- Wall-clock training time: 8.7 min
- Note: Validation numbers are on validation seeds only. Run `python -m reinforcement_learning.evaluate` for held-out test seeds.
- Last logged episode 60: reward -9.6, epsilon 0.36, mean loss 0.2197

## Fixed-time vs Webster vs DQN (held-out seeds, identical demand)

- Generated: 2026-12-01T10:35:42 | seeds: [20000, 20001, 20002, 20003, 20004] | 900 s per run
- Demand (veh/h): {'N': 800.0, 'S': 800.0, 'E': 300.0, 'W': 300.0} | green limits 10-60 s
- Fixed-time plan (s): [35.0, 10.0, 35.0, 10.0] | DQN checkpoint: D:\AdaptiveTrafficRL\AdaptiveTrafficRL\models\dqn\best.pt (50 training episodes)
- Webster plan (s): [36.1, 13.5, 13.5, 10.0] | cycle 89.1 s (formula C0 = 84.2 s) | Y = 0.6554 | L = 16.0 s

Summary table (VIA AI paper style, mean over seeds):

| algorithm | Average waiting time (s) | Average queue length (veh) | Throughput (veh/h) | Average travel time (s) | Stopped vehicles (avg) | Total delay (s) |
|---|---|---|---|---|---|---|
| DQN | 28.12 | 17.05 | 1930.40 | 67.38 | 17.05 | 20997.57 |
| Webster | 24.90 | 14.91 | 1983.20 | 65.10 | 14.91 | 17924.52 |
| Fixed-time | 43.10 | 25.92 | 1915.20 | 81.28 | 25.92 | 28803.50 |

Improvement is positive when the DQN is better.

| metric | fixed_time | dqn | fixed_time_std | dqn_std | improvement_% | dqn_better_in_seeds | webster | webster_std | improvement_vs_webster_% | dqn_better_than_webster_in_seeds | webster_vs_fixed_% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Average waiting time (s) | 43.10 | 28.12 | 8.94 | 9.70 | 34.76 | 5/5 | 24.90 | 2.57 | -12.91 | 3/5 | 42.22 |
| Average queue length (veh) | 25.92 | 17.05 | 7.27 | 7.37 | 34.22 | 5/5 | 14.91 | 2.63 | -14.40 | 3/5 | 42.50 |
| Throughput (veh/h) | 1915.20 | 1930.40 | 76.18 | 101.89 | 0.79 | 3/5 | 1983.20 | 145.20 | -2.66 | 0/5 | 3.55 |
| Average travel time (s) | 81.28 | 67.38 | 5.83 | 6.58 | 17.10 | 5/5 | 65.10 | 3.43 | -3.50 | 2/5 | 19.91 |
| Stopped vehicles (avg) | 25.92 | 17.05 | 7.27 | 7.37 | 34.22 | 5/5 | 14.91 | 2.63 | -14.40 | 3/5 | 42.50 |
| Total delay (s) | 28803.50 | 20997.57 | 7633.30 | 7589.71 | 27.10 | 5/5 | 17924.52 | 3036.34 | -17.14 | 1/5 | 37.77 |

Per-seed improvement % (DQN vs fixed-time):

| seed | avg_waiting_time_s | avg_queue_length | throughput_veh_per_hour | avg_travel_time_s | avg_stopped_vehicles | total_delay_s |
|---|---|---|---|---|---|---|
| 20000 | 43.00 | 43.00 | -0.20 | 20.90 | 43.00 | 33.00 |
| 20001 | 39.70 | 39.70 | -1.20 | 20.80 | 39.70 | 29.80 |
| 20002 | 20.40 | 20.30 | 4.00 | 10.30 | 20.30 | 17.00 |
| 20003 | 34.70 | 34.70 | 0.20 | 15.50 | 34.70 | 27.80 |
| 20004 | 41.10 | 41.10 | 1.10 | 18.30 | 41.10 | 33.20 |

Context (mean over seeds):

|  | dqn | fixed_time | webster |
|---|---|---|---|
| vehicles_entered | 535.80 | 535.60 | 535.80 |
| vehicles_arrived | 482.60 | 478.80 | 495.80 |
| vehicles_in_network_end | 53.20 | 56.80 | 40.00 |
| phase_switches | 52.00 | 34.00 | 39.00 |
| max_queue_length | 40.60 | 60.20 | 34.40 |

Per-seed improvement % (DQN vs Webster):

| seed | avg_waiting_time_s | avg_queue_length | throughput_veh_per_hour | avg_travel_time_s | avg_stopped_vehicles | total_delay_s |
|---|---|---|---|---|---|---|
| 20000 | 2.50 | 2.50 | 0.00 | -2.60 | 2.50 | -5.80 |
| 20001 | 2.90 | 2.90 | -4.70 | 1.20 | 2.90 | -6.00 |
| 20002 | -57.70 | -57.70 | -5.20 | -11.00 | -57.70 | -50.00 |
| 20003 | 9.00 | 9.00 | -1.30 | 3.20 | 9.00 | 5.30 |
| 20004 | -12.90 | -12.90 | -1.40 | -7.60 | -12.90 | -17.00 |

## Emergency priority (simulated ambulances, simulation ground-truth detection)

- Base controller: webster | scheduled ambulances: [[100.0, 'N', 'straight'], [260.0, 'E', 'left'], [430.0, 'W', 'straight']]
- Detection source: simulation_ground_truth (simulated)

| vehicle_id | approach | required_phase | clear_s_no_priority | wait_s_no_priority | clear_s_priority | wait_s_priority | green_after_detection_s | status_priority | time_saved_s |
|---|---|---|---|---|---|---|---|---|---|
| amb_144 | E | EW_LEFT | 42.00 | 26.00 | 11.00 | 0.00 | 4.00 | cleared | 31.00 |
| amb_217 | W | EW_THROUGH | 79.00 | 53.00 | 14.00 | 0.00 | 4.00 | cleared | 65.00 |
| amb_47 | N | NS_THROUGH | 56.00 | 41.00 | 11.00 | 0.00 | 4.00 | cleared | 45.00 |

Cost/benefit for overall traffic (priority minus no priority):

| metric | no_priority | priority | difference |
|---|---|---|---|
| avg_waiting_time_s | 21.90 | 28.13 | 6.22 |
| avg_queue_length | 11.39 | 14.63 | 3.24 |
| throughput_veh_per_hour | 1698.00 | 1710.00 | 12.00 |
| avg_travel_time_s | 61.12 | 68.28 | 7.16 |
| avg_stopped_vehicles | 11.39 | 14.63 | 3.24 |
| total_delay_s | 9230.09 | 11310.25 | 2080.16 |
