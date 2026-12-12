# Existing budget-5,000 workflows (exploratory)

| n | method | feasible / 30 | mean HV | SD | paired ΔHV vs Perlin [95% CI] |
|---:|---|---:|---:|---:|---|
| 10 | paper_aligned_truncated | 30 | 0.274007 | 0.000000 | reference |
| 10 | weighted_sum_sa | 29 | 0.264070 | 0.049963 | -0.009937 [-0.028716, -0.000146] |
| 10 | feasible_first_nsga2 | 20 | 0.182672 | 0.131377 | -0.091336 [-0.137004, -0.045668] |
| 12 | paper_aligned_truncated | 30 | 0.312442 | 0.003918 | reference |
| 12 | weighted_sum_sa | 30 | 0.332338 | 0.003291 | +0.019896 [+0.018116, +0.021680] |
| 12 | feasible_first_nsga2 | 30 | 0.331010 | 0.003768 | +0.018568 [+0.016475, +0.020737] |
| 14 | paper_aligned_truncated | 30 | 0.340160 | 0.005695 | reference |
| 14 | weighted_sum_sa | 30 | 0.377212 | 0.002553 | +0.037052 [+0.034632, +0.039271] |
| 14 | feasible_first_nsga2 | 30 | 0.378591 | 0.003672 | +0.038431 [+0.036108, +0.040717] |

All 270 cells are existing runs. No-feasible runs contribute HV zero. Paired percentile bootstrap uses 10,000 resamples and fixed seed 20261014; intervals are descriptive. Full three-pair contrasts: paired_differences.json.
