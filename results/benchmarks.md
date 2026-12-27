# Downstream benchmarks

All four tasks were evaluated for the original checkpoint and ten uniformly pruned variants. Values are percentages. ARC-Easy, ARC-Challenge, and HellaSwag use normalized accuracy. WinoGrande uses accuracy.

| Model | ARC-Easy | ARC-Challenge | WinoGrande | HellaSwag |
|---|---:|---:|---:|---: |
| baseline | 86.45 | 64.59 | 66.54 | 73.95 |
| abs-25 | 82.58 | 57.08 | 64.88 | 70.23 |
| token-25 | 81.86 | 57.34 | 64.48 | 69.84 |
| frequency-25 | 83.84 | 59.30 | 63.93 | 70.85 |
| reap-25 | 76.77 | 50.17 | 62.83 | 66.60 |
| hope-25 | 77.40 | 51.02 | 63.14 | 68.33 |
| abs-50 | 67.09 | 39.08 | 62.35 | 58.88 |
| token-50 | 66.37 | 39.85 | 62.27 | 57.92 |
| frequency-50 | 64.90 | 41.13 | 62.35 | 56.84 |
| reap-50 | 59.72 | 34.81 | 54.22 | 48.79 |
| hope-50 | 61.62 | 35.24 | 57.93 | 53.52 |

Frequency or absolute perturbation leads among the uniformly pruned variants, depending on task and budget. Global and iterative recipes were evaluated on development cross-entropy only. The table contains aggregate scores from the historical run.
