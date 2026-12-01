# New SAC Flight1 — Evaluation Data Handoff

## 1. Overview

This folder contains the main evaluation results for New SAC Flight1, comparing PID-only and PID+SAC under two wind conditions:

- Old Wind: 2–7 m/s (`training_range`)
- New Wind: 18–22 m/s (`gusty_top`)

All paired experiments use seeds 300000–300009.

A total of 560 formal evaluation flights were conducted, including repeated flights for additional time-series and controller diagnostics.

## 2. Dataset Description

| File | Description |
|---|---|
| overall_flights_old_wind.csv | Individual flight results under Old Wind |
| overall_flights_new_wind.csv | Individual flight results under New Wind |
| overall_summary_old_wind.csv | Overall performance summary under Old Wind |
| overall_summary_new_wind.csv | Overall performance summary under New Wind |
| all_recovery_metrics.csv | Seed-level gust recovery metrics |
| recovery_summary.csv | Aggregated gust recovery results |
| all_turn_metrics.csv | Seed-level sharp turn recovery metrics |
| turn_recovery_summary.csv | Aggregated sharp turn recovery results |
| wind_direction_comparison.csv | RMSE comparison across wind directions |
| wind_direction_paired_metrics.csv | Paired PID-only and PID+SAC results |
| wind_direction_seed_metrics.csv | Individual flight metrics by wind direction |
| wind_direction_summary.csv | Aggregated wind direction results |
| sac_correction_seed_metrics.csv | Seed-level SAC correction and PID integral metrics |
| sac_correction_summary.csv | Aggregated controller diagnostic results |
| sac_pid_torque_correlations.csv | Per-flight torque and attitude integral correlations |

## 3. Experimental Design

| Experiment | Flights |
|---|---:|
| Overall Performance | 240 |
| Hover Position Error Over Time | 40 |
| Gust Recovery | 80 |
| Sharp Turn Recovery | 40 |
| Wind Direction Analysis | 120 |
| SAC Correction and PID Integral | 40 |
| Total | 560 |

## 4. Key Findings

- Under Old Wind, PID-only generally achieves lower position RMSE.
- Under New Wind, PID+SAC improves tracking accuracy across all six evaluated open-scene scenarios.
- SAC reduces peak additional gust error by approximately 43.0% under Old Wind and 31.8% under New Wind.
- Under New Wind, SAC reduces peak sharp turn error by approximately 44.4%.
- Under New Wind, SAC reduces RMSE by 32.7%, 41.0%, and 40.1% for headwind, tailwind, and crosswind, respectively.
- During the crosswind experiments, SAC reduces the average horizontal PID integral by approximately 5% under New Wind.

## 5. Suggested Statistical Analysis

- Match PID-only and PID+SAC results using the same seed, wind condition, and scenario.
- Calculate paired differences and confidence intervals.
- Consider the Wilcoxon signed-rank test for paired comparisons.
- Report effect sizes alongside statistical significance.
- Analyze failed flights and completion rates separately.
- Account for repeated seeds across scenarios rather than treating every flight as an independent sample.

## 6. Important Limitations

- Some failed flights have shorter observation periods.
- Gust recovery uses an additional-error threshold of 0.01 m.
- Sharp turn recovery uses an absolute position-error threshold of 0.1 m.
- Recovery requires remaining below the corresponding threshold through the observation window, for at least one second.
- Recovery time averages include recovered flights only.
- Completion and failure are separate outcomes. An unfinished flight is not necessarily a failed flight.
- Wind direction experiments use fixed mean wind directions while retaining turbulence.
- SAC correction experiments only cover crosswind.
- Roll and pitch integral correlations are undefined because the corresponding integral values are constant.
- Correlation does not establish causation.
- Repeated diagnostic flights must not be counted as additional independent observations.

All original time-series data, evaluation scripts, and figures are preserved in Evaluation_Nate_New.

This dataset contains New SAC Flight1 results only. Historical Old SAC results are maintained separately.