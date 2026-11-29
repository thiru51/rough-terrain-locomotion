Grid: 6 terrain types x 5 difficulty levels, 960 robots, forward command 0.6 m/s, 20 s per episode.

| Policy | Sees | Survival | Distance (m) | Vel. error (m/s) | Action change | Power (W) |
|---|---|---|---|---|---|---|
| teacher (privileged) | proprio + height scan | 88.6% | 8.60 | 0.143 | 3.61 | 56 |
| PPO (blind MLP) | proprio only | 79.7% | 5.98 | 0.285 | 3.36 | 71 |
| TERT w/o OC | proprio only | 60.9% | 6.65 | 0.224 | 3.37 | 60 |
| TERT | proprio only | 77.3% | 8.34 | 0.135 | 3.31 | 58 |
| TERT no-history w/o OC | proprio only | 57.6% | 5.24 | 0.285 | 2.94 | 50 |
| TERT no-history | proprio only | 73.2% | 7.87 | 0.142 | 3.31 | 57 |

Survival by terrain type (all levels):

| Policy | stairs_down | stairs_up | boxes | rough | slope_down | slope_up |
|---|---|---|---|---|---|---|
| teacher (privileged) | 70% | 84% | 78% | 100% | 100% | 100% |
| PPO (blind MLP) | 36% | 85% | 61% | 98% | 99% | 99% |
| TERT w/o OC | 23% | 18% | 57% | 91% | 82% | 94% |
| TERT | 48% | 48% | 74% | 98% | 99% | 98% |
| TERT no-history w/o OC | 22% | 22% | 41% | 85% | 88% | 86% |
| TERT no-history | 41% | 38% | 66% | 94% | 100% | 100% |

Distance (m) on the hardest level (L4):

| Policy | stairs_down | stairs_up | boxes | rough | slope_down | slope_up |
|---|---|---|---|---|---|---|
| teacher (privileged) | 2.09 | 1.40 | 7.73 | 10.73 | 10.15 | 10.45 |
| PPO (blind MLP) | 0.60 | 0.77 | 0.97 | 10.26 | 11.06 | 10.22 |
| TERT w/o OC | 2.07 | 0.47 | 5.45 | 8.77 | 9.40 | 6.71 |
| TERT | 4.89 | 0.45 | 6.94 | 10.77 | 10.50 | 10.10 |
| TERT no-history w/o OC | 1.94 | 0.43 | 3.42 | 6.68 | 7.58 | 5.47 |
| TERT no-history | 4.75 | 0.48 | 6.66 | 9.54 | 10.00 | 10.03 |

Online correction, measured while the student drives (training terrain mix):

| Variant | Round | Falls / robot-minute | Mean step reward |
|---|---|---|---|
| teacher | - | 0.215 | 0.0362 |
| tert | 0 | 1.286 | 0.0314 |
| tert | 1 | 0.835 | 0.0343 |
| tert | 2 | 0.521 | 0.0344 |
| tert | 3 | 0.735 | 0.0343 |
| tert | 4 | 0.794 | 0.0344 |
| tert | 5 | 0.938 | 0.0340 |
| tert | 6 | 0.814 | 0.0340 |
| tert | 7 | 0.867 | 0.0342 |
| tert | final | 0.741 | 0.0340 |
| nohist | 0 | 2.279 | 0.0288 |
| nohist | 1 | 1.356 | 0.0323 |
| nohist | 2 | 1.011 | 0.0330 |
| nohist | 3 | 1.104 | 0.0332 |
| nohist | 4 | 0.861 | 0.0334 |
| nohist | 5 | 0.955 | 0.0330 |
| nohist | 6 | 1.066 | 0.0334 |
| nohist | 7 | 1.022 | 0.0334 |
| nohist | final | 1.122 | 0.0336 |

Evaluation-seed check (same checkpoints; spawn poses and sensor noise re-drawn):

| Policy | seed0 | seed1 | mean survival | mean distance (m) |
|---|---|---|---|---|
| teacher (privileged) | 88.6% | 86.0% | 87.3% | 8.62 |
| PPO (blind MLP) | 79.7% | 77.2% | 78.4% | 5.95 |
| TERT w/o OC | 60.9% | 58.3% | 59.6% | 6.61 |
| TERT | 77.3% | 74.7% | 76.0% | 8.32 |
| TERT no-history w/o OC | 57.6% | 55.9% | 56.8% | 5.16 |
| TERT no-history | 73.2% | 70.0% | 71.6% | 7.80 |
