# Dataset Doctor

A Python toolkit for validating, scoring, filtering, versioning and releasing robot demonstration datasets, demonstrated on the LeRobot PushT dataset.

Dataset Doctor inspects a LeRobot-format dataset, detects corrupted or unreliable episodes, scores each episode, quarantines the bad ones, and produces a hash-verified release. It also measures how data quality affects a downstream behavior-cloning policy.

## Key results

All numbers come from the JSON files in `reports/`. They are workload-specific (one dataset, one machine) and should not be read as general performance claims.

| Area | Result | Source |
| --- | --- | --- |
| Dataset | 206 episodes, 25,650 rows, 10 fps, 96×96 video | `day22_parquet_benchmark.json` |
| Fault detection (6 injected faults, one per type) | Recall 1.00, precision 0.11, F1 0.20 (6 TP, 48 FP, 0 FN, 152 TN) | `day15_fault_detection_benchmark.json` |
| Analytics: DuckDB vs Pandas | 4.05× faster (0.057 s vs 0.232 s median), 448,753 vs 110,689 rows/s, identical results | `day22_parquet_benchmark.json` |
| Resource profile (isolated processes) | DuckDB 0.144 s / 173 MB; Pandas 0.728 s / 155 MB; parallel DuckDB 0.519 s / ~202 MB | `day24_resource_profile.json` |
| Behavior cloning (state → action, 31 held-out test episodes) | MSE 353.7 vs 10,201.6 for a mean-action baseline (96.5% lower) | `day25_behavior_cloning.json` |
| Corrupted-data scoring (injected dataset) | 152 excellent, 42 acceptable, 11 poor, 1 rejected; mean score 95.05 | `day27_corrupted_quality.json` |
| Versioning | 207 hashed files per release; version comparison reports 0 changes between identical releases | `day21_version_comparison.json` |
| Tests | 187 passing | `final_project_audit.json` |

Clean / corrupted / filtered policy comparison (`day27_corruption_impact.json`):

| Training data | Test MSE | Test MAE | Test RMSE |
| --- | --- | --- | --- |
| Clean | 352.44 | 13.47 | 18.77 |
| Corrupted (6 of 206 episodes fault-injected) | 352.82 | 13.37 | 18.78 |
| Filtered by Dataset Doctor | 352.82 | 13.37 | 18.78 |

All three policies score within 0.1% MSE of each other on the clean test set, and the filtered result is identical to the corrupted one. See Known issues for what that does and does not show.

## What it does

- **Ingestion and inspection:** download from Hugging Face, inspect LeRobot layout, read Parquet schemas.
- **Validation:** required columns, NaN/inf values, frame-index gaps and duplicates, timestamp problems (duplicates, backwards, irregular intervals), frozen sensors, and state/action discontinuities (median/MAD thresholds).
- **Video checks:** PyAV timestamp extraction, episode-level video-to-robot timestamp matching with one-to-one assignment, clock-drift estimate, duplicate and frozen frame detection.
- **Anomaly detection:** robust Z-score, Isolation Forest on robot features, and multimodal Isolation Forest on robot plus video features, with per-episode explanations of the most deviant features.
- **Fault injection and benchmarking:** six injected fault types (timestamp jump, dropped frame, frozen sensor, action spike, NaN corruption, duplicate frame), with per-fault detection results.
- **Scoring and quarantine:** weighted per-episode quality score (100-point baseline), configurable filtering policy, row and episode conservation checks.
- **Release gate and versioning:** policy-controlled release candidate, SHA-256 content-addressed versions, manifest verification (detects tampering and missing files), version comparison.
- **Analytics:** DuckDB analytics over Parquet, Pandas reference implementation, threaded parallel version, memory/CPU profiling.
- **Downstream experiments:** MLP behavior cloning on PushT, raw vs filtered and clean vs corrupted vs filtered comparisons.
- **CLI:** `dd health | validate | score | filter | release | create-version | verify-version | compare-versions | pipeline`.

## Quick start

```bash
git clone https://github.com/dineshkrishnakumarkaushik2006-netizen/dataset-doctor.git
cd dataset-doctor
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python scripts/dd.py health
python scripts/dd.py --help
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

Run the scoring-to-release pipeline:

```bash
python scripts/dd.py pipeline \
  --dataset experiments/fault_detection/injected_dataset \
  --quality-report reports/day29_pipeline_quality.json \
  --output datasets/day29_pipeline_release/pusht \
  --minimum-score 75
```

The pipeline stops on the first failing stage.

## Dataset

[LeRobot PushT](https://huggingface.co/datasets/lerobot/pusht): 206 episodes, 25,650 rows, 2-D observation state, 2-D action, one shared video file. The raw dataset is not committed; download it with the ingestion script.

## Project layout

```text
src/dataset_doctor/   library: ingestion, validators, anomaly, scoring,
                      fault_injection, release, analytics, training
scripts/              entry points (dd.py CLI, experiments)
tests/                187 tests
benchmarks/           benchmark code
experiments/          fault-detection and training experiments
reports/              JSON results referenced above
docs/                 DEMO.md, FINAL_TECHNICAL_REPORT.md
```

## Known issues and limitations

These are listed up front because several affect how far the results above can be trusted.

- **Low precision on fault detection.** Recall is 1.00 but only six faults were injected (one per type), and 48 of 200 clean episodes were flagged (precision 0.11). The result shows the validators catch these faults, not that they are accurate on real data.
- **Threshold calibration did not improve anything yet.** `day17_threshold_calibration.json` reports the same precision (0.029) for the baseline and the best candidate, with all 200 clean episodes flagged.
- **Scoring on the raw dataset is not informative.** In `day18_quality_report.json`, all 206 episodes score exactly 90.0, so filtering quarantined 0 episodes and the raw vs filtered policy comparison (`day26_raw_vs_filtered.json`) compares identical data. The deductions are labelled `detected` / `detected_checks`, which are result fields rather than validator names. The injected-dataset scoring (`day27_corrupted_quality.json`) uses the real validator names and does produce a spread of scores. Treat the day 18/19/26 results as invalid until the scorer is fixed and they are re-run.
- **The corruption-impact experiment shows no effect.** Injecting faults into 6 of 206 episodes did not measurably change the policy (MSE 352.44 clean vs 352.82 corrupted). The filtered policy matches the corrupted one to every digit, which means the filter removed nothing from the training data (consistent with the scorer issue above). This experiment does not yet show that filtering improves downstream performance.
- **Parallel processing is slower than sequential on this dataset.** Threaded DuckDB took 0.49 to 0.91 s against 0.053 s sequential (0.06× to 0.11× speed). Going from 1 to 8 workers is 1.9× faster, but the dataset is too small for parallelism to pay off.
- **Isolation Forest flags a fixed fraction.** `contamination = 0.05` means about 5% of episodes (11 of 206) are flagged by construction.
- **Scoring weights are heuristic**, not empirically validated.
- **Behavior cloning is offline.** It is a state-to-action baseline evaluated on held-out episodes, not closed-loop or visual policy performance. The mean-action baseline it is compared against is weak.
- **The release output is a per-episode Parquet set**, not a fully reconstructed LeRobot dataset with video and complete episode metadata.
- Evidence comes from a single dataset and robot embodiment.
