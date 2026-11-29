Grid: 6 terrain types x 5 difficulty levels, 960 robots, forward command 0.6 m/s, 20 s per episode.

| Policy | Sees | Survival | Distance (m) | Vel. error (m/s) | Action change | Power (W) |
|---|---|---|---|---|---|---|
| teacher (privileged) | proprio + height scan | 88.6% | 8.60 | 0.143 | 3.61 | 56 |
| PPO (blind MLP) | proprio only | 67.9% | 6.01 | 0.211 | 3.99 | 67 |
| TERT w/o OC | proprio only | 61.8% | 3.42 | 0.332 | 3.10 | 47 |
| TERT | proprio only | 76.4% | 8.07 | 0.133 | 3.59 | 58 |
| TERT no-history w/o OC | proprio only | 70.7% | 7.56 | 0.136 | 3.56 | 58 |
| TERT no-history | proprio only | 75.4% | 8.15 | 0.124 | 3.58 | 58 |

Survival by terrain type (all levels):

| Policy | stairs_down | stairs_up | boxes | rough | slope_down | slope_up |
|---|---|---|---|---|---|---|
| teacher (privileged) | 70% | 84% | 78% | 100% | 100% | 100% |
| PPO (blind MLP) | 16% | 26% | 67% | 99% | 99% | 100% |
| TERT w/o OC | 58% | 11% | 37% | 86% | 97% | 82% |
| TERT | 49% | 46% | 66% | 98% | 100% | 100% |
| TERT no-history w/o OC | 39% | 34% | 60% | 95% | 98% | 98% |
| TERT no-history | 47% | 44% | 68% | 97% | 99% | 99% |

Distance (m) on the hardest level (L4):

| Policy | stairs_down | stairs_up | boxes | rough | slope_down | slope_up |
|---|---|---|---|---|---|---|
| teacher (privileged) | 2.09 | 1.40 | 7.73 | 10.73 | 10.15 | 10.45 |
| PPO (blind MLP) | 1.64 | 0.29 | 0.94 | 10.36 | 10.26 | 9.72 |
| TERT w/o OC | 3.74 | 0.40 | 2.71 | 3.78 | 6.32 | 3.32 |
| TERT | 3.81 | 0.45 | 7.13 | 10.55 | 9.91 | 9.98 |
| TERT no-history w/o OC | 4.77 | 0.47 | 5.87 | 9.70 | 9.76 | 9.20 |
| TERT no-history | 5.05 | 0.53 | 6.44 | 10.74 | 10.05 | 9.50 |

Online correction, measured while the student drives (training terrain mix):

| Variant | Round | Falls / robot-minute | Mean step reward |
|---|---|---|---|
| teacher | - | 0.215 | 0.0362 |
| tert | 0 | 1.187 | 0.0326 |
| tert | 1 | 0.592 | 0.0354 |
| tert | 2 | 0.521 | 0.0350 |
| tert | 3 | 0.612 | 0.0353 |
| tert | 4 | 0.636 | 0.0346 |
| tert | 5 | 0.771 | 0.0346 |
| tert | 6 | 0.729 | 0.0345 |
| tert | 7 | 0.835 | 0.0347 |
| tert | final | 0.806 | 0.0343 |
| nohist | 0 | 1.310 | 0.0336 |
| nohist | 1 | 1.014 | 0.0341 |
| nohist | 2 | 0.990 | 0.0342 |
| nohist | 3 | 0.896 | 0.0340 |
| nohist | 4 | 1.107 | 0.0341 |
| nohist | 5 | 1.011 | 0.0342 |
| nohist | 6 | 1.040 | 0.0342 |
| nohist | 7 | 0.885 | 0.0340 |
| nohist | final | 0.949 | 0.0340 |

Evaluation-seed check (same checkpoints; spawn poses and sensor noise re-drawn):

| Policy | seed0 | seed1 | mean survival | mean distance (m) |
|---|---|---|---|---|
| teacher (privileged) | 88.6% | 86.0% | 87.3% | 8.62 |
| PPO (blind MLP) | 67.9% | 68.1% | 68.0% | 6.02 |
| TERT w/o OC | 61.8% | 62.0% | 61.9% | 3.43 |
| TERT | 76.4% | 73.2% | 74.8% | 8.00 |
| TERT no-history w/o OC | 70.7% | 70.1% | 70.4% | 7.62 |
| TERT no-history | 75.4% | 74.2% | 74.8% | 8.19 |
