# Dataset Doctor
### Robotics Dataset Quality Intelligence Platform

Dataset Doctor is a Python-based data quality and validation platform designed to inspect robotics datasets, detect corrupted or unreliable demonstrations, and identify potential issues before training machine learning models.

The project currently uses the **LeRobot PushT dataset** and implements structural inspection, episode-level validation, sensor integrity checks, discontinuity detection, and timestamp synchronization diagnostics.

## Why Dataset Doctor?

Robotics training datasets contain multiple types of information, including:

- Robot observations and states
- Actions and control signals
- Timestamps and frame indices
- Camera and video streams
- Episode metadata

Corrupted timestamps, frozen sensors, abnormal state transitions, and synchronization errors can negatively affect model training.

Dataset Doctor aims to identify these problems through automated validation and quality analysis.

## Current Features

### Dataset Ingestion and Inspection
- Download sample datasets from Hugging Face.
- Inspect LeRobot dataset directory structures.
- Identify metadata, Parquet shards, and video directories.
- Read Parquet schemas and sample records using PyArrow.

### Dataset Exploration
- Inspect dataset schemas and episode structure.
- Analyze timestamps and frame indices.
- Examine numerical feature distributions.
- Generate exploratory reports and visualizations.

### Structural Validation
- Required-column validation.
- Missing and invalid numeric value detection.
- NaN and infinity detection.
- Frame-index validation.
- Duplicate and missing frame detection.

### Timestamp Validation
- Detect duplicate timestamps.
- Detect non-finite timestamps.
- Detect timestamps moving backwards.
- Identify irregular timestamp intervals when an expected frame rate is provided.

### Frozen Sensor Detection
- Detect consecutive repeated sensor readings.
- Identify potentially frozen dimensions in multi-dimensional signals.
- Report affected frame ranges and frozen values.

### State and Action Discontinuity Detection
- Detect unusually large changes between consecutive observations.
- Identify sudden action-space discontinuities.
- Use robust median and MAD-based thresholds.
- Report suspicious transitions with frame-level information.

### Timestamp Synchronization Diagnostics
- Compare timestamps between reference and secondary streams.
- Identify timestamp misalignment.
- Calculate median and maximum synchronization error.
- Estimate clock drift using linear regression.
- Report potentially misaligned samples.

**Note:** Synchronization currently operates on timestamp arrays. Actual video-frame extraction, one-to-one frame matching, and dropped-frame analysis are still under development.

###  Episode-Level Video-to-Robot Synchronization

- Extract video presentation timestamps using PyAV.
- Load episode-specific robot timestamps from Parquet.
- Perform monotonic one-to-one timestamp matching.
- Prevent reuse of camera frames across robot samples.
- Report unmatched robot samples and video frames.
- Calculate synchronization error statistics.
- Estimate clock drift in parts per million.
- Generate episode-level JSON synchronization reports.

### Episode-Level Video–Robot Synchronization

- Extracted video frame timestamps using PyAV.
- Loaded robot episode timestamps from Parquet.
- Mapped shared video files to individual episodes using metadata.
- Implemented one-to-one timestamp matching.
- Detected unmatched frames and synchronization errors.
- Measured match rate, mean/max timestamp error and clock drift.
- Achieved **100% timestamp match rate** for PushT Episode 0.

### Statistical Anomaly Detection

- Extracted episode-level statistical features.
- Calculated robot state and action movement statistics.
- Implemented robust Z-score anomaly detection using median and MAD.
- Added IQR fallback for low-variation features.
- Detected unusual episode behavior and non-finite values.
- Generated statistical anomaly reports.

### Machine Learning Anomaly Detection

- Implemented Isolation Forest anomaly detection.
- Built numerical feature matrices from episode statistics.
- Excluded invalid and incomplete feature records.
- Applied reproducible model configuration using a fixed random seed.
- Generated episode-level anomaly predictions and anomaly scores.
- Created automated anomaly detection reports.

### Multimodal Anomaly Detection

- Combined robot state/action features with video features.
- Extracted video brightness and contrast statistics.
- Measured frame-to-frame visual changes.
- Detected frozen and near-duplicate video frames.
- Implemented multimodal feature extraction.
- Optimized video processing to decode each unique video only once.
- Applied Isolation Forest to combined robot and video features.

### Anomaly Explainability Engine

- Implemented robust feature-deviation analysis.
- Identified the most unusual features in each episode.
- Separated robot-related and video-related anomalies.
- Ranked the strongest contributing deviations.
- Generated human-readable anomaly explanations.
- Produced dataset-level feature summaries.

### Controlled Fault Injection

- Built a controlled dataset corruption framework.
- Injected six types of faults:
  - Timestamp jumps.
  - Dropped frames.
  - Frozen sensors.
  - Action spikes.
  - NaN corruption.
  - Duplicate frames.
- Preserved the original dataset through copied working data.
- Generated fault ground-truth records.
- Created reproducible corrupted datasets for testing.

### Fault Detection Benchmarking

- Built an automated fault-detection benchmark runner.
- Evaluated validators against injected faults.
- Calculated true positives, false positives, false negatives and true negatives.
- Measured precision, recall and F1-score.
- Evaluated detection performance across six fault categories.
- Achieved **100% recall** on the six injected fault cases.
- Identified false-positive problems in clean episodes.

### Validator-Level False Positive Analysis

- Analyzed false positives separately for each validator.
- Measured clean-episode and injected-episode detection rates.
- Identified validators responsible for excessive anomaly flags.
- Tracked validator execution errors.
- Generated validator-level attribution reports.
- Produced recommendations for improving detection reliability.

### Evidence-Based Threshold Calibration

- Implemented automated threshold tuning.
- Evaluated multiple discontinuity Z-score thresholds.
- Evaluated multiple frozen-sensor minimum run lengths.
- Compared candidate configurations using precision, recall and F1-score.
- Selected the best-performing threshold combination.
- Generated threshold calibration reports.

### Episode Quality Scoring Engine

- Implemented weighted episode-quality scoring.
- Assigned validator-specific quality penalties.
- Calculated scores from a 100-point baseline.
- Categorized episodes as excellent, acceptable, poor or rejected.
- Tracked validation errors and manual-review requirements.
- Generated dataset-level quality summaries.

### Episode Filtering and Quarantine Engine

- Implemented configurable dataset filtering policies.
- Classified episodes using quality scores and review requirements.
- Separated accepted episodes from quarantined episodes.
- Exported episode-level Parquet datasets.
- Preserved dataset metadata.
- Added checks for episode and row conservation.
- Generated filtering and quarantine reports.

### Content-Addressed Dataset Versioning

- Implemented SHA-256 file hashing.
- Created deterministic dataset version identifiers.
- Generated dataset manifests containing file-level metadata.
- Recorded file sizes, row counts and episode identifiers.
- Included provenance information from filtering reports.
- Implemented dataset version verification.
- Added tampering and missing-file detection.
- Generated a versioned PushT release manifest containing **207 hashed files**.

## Dataset Version Comparison

Dataset Doctor can compare two content-addressed dataset releases.

The comparison engine identifies:

- Added, removed, modified, and unchanged Parquet files.
- Added, removed, modified, and unchanged episodes.
- Dataset episode, row, and file count differences.
- Episode-level quality score changes.
- Episode-level filtering decision changes.
- Filtering provenance hash changes.

## High-Performance Parquet Analytics

Implemented a DuckDB-based analytics engine for robotics demonstration datasets.

### Features

- Direct analytical queries over multiple Parquet files.
- Episode-level aggregation using SQL.
- Detection of duplicate frame indices.
- Estimation of missing frame indices.
- Duplicate and backward timestamp detection.
- Timestamp duration and gap statistics.
- Pandas reference implementation.
- DuckDB vs Pandas performance benchmarking.
- Throughput measurement in rows per second.
- JSON benchmark reports.


## Parallel Robotics Dataset Processing

Implemented concurrent Parquet analytics using Python
ThreadPoolExecutor and independent DuckDB connections.

Features:
- Configurable worker counts.
- Configurable Parquet batch sizes.
- Concurrent batch processing.
- Sequential versus parallel benchmarking.
- Execution time and throughput measurements.
- Aggregate result consistency checks.
- Automated tests for worker and batch validation.

Benchmark:
- Dataset: Filtered PushT
- Parquet files: 206
- Worker configurations: 1, 2, 4, 8
- Repetitions: 3
- Report: reports/day23_parallel_benchmark.json


## Memory and Resource Profiling

Implemented isolated-process resource profiling for robotics
Parquet analytics.

Features:
- Peak resident memory measurement.
- CPU time measurement.
- Wall-clock execution measurement.
- Independent process execution for each benchmark run.
- DuckDB versus Pandas versus parallel DuckDB comparison.
- Result consistency verification.
- JSON resource profiling report.

Benchmark configuration:
- Dataset: Filtered PushT
- Repetitions: 3
- Parallel workers: 8
- Batch size: 8

Report:
reports/day24_resource_profile.json


## PushT Behavior Cloning

Implemented a low-dimensional robot behavior-cloning pipeline
using filtered PushT demonstrations.

Features:
- Parquet demonstration ingestion.
- Episode-level train/validation/test splitting.
- Prevention of episode leakage.
- Training-only feature normalization.
- MLP state-to-action policy.
- Validation-based checkpoint selection.
- Held-out test evaluation.
- Mean-action baseline comparison.
- Training history and model artifact export.

Model:
- Input: observation.state
- Output: action
- Architecture: 128 → 128 hidden layers
- Activation: ReLU
- Optimizer: Adam

Artifacts:
- experiments/pusht_training/day25/pusht_bc_policy.joblib
- experiments/pusht_training/day25/metrics.json
- reports/day25_behavior_cloning.json

Scope:
Low-dimensional state-to-action behavior cloning.
This experiment does not yet establish visual policy learning
or successful closed-loop simulation performance.


## Raw vs Filtered Policy Comparison

Implemented a controlled experiment comparing behavior-cloning
policies trained on raw and quality-filtered PushT demonstrations.

Features:
- Raw and filtered Parquet ingestion.
- Identification of quarantined episodes.
- Shared episode-level validation and test splits.
- Raw-only episodes included in raw-policy training.
- Identical held-out accepted test episodes for both policies.
- Independent training-only feature normalization.
- Identical MLP architecture and random seed.
- Validation-based checkpoint selection.
- Test MSE, MAE and RMSE comparison.
- Accepted-episode content comparison.

Policies:
- Raw demonstration policy.
- Filtered demonstration policy.

Artifacts:
- experiments/pusht_training/day26/raw_policy.joblib
- experiments/pusht_training/day26/filtered_policy.joblib
- experiments/pusht_training/day26/comparison_report.json
- reports/day26_raw_vs_filtered.json

Objective:
Measure whether quality filtering changes downstream
robot action-prediction performance.

Evaluation scope:
Offline held-out action prediction, not closed-loop
robot simulation.


## Controlled Corruption Impact Evaluation

Built a controlled experiment to evaluate how corrupted
robot demonstrations affect downstream behavior cloning.

Dataset conditions:
- Clean PushT demonstrations.
- Fault-injected PushT demonstrations.
- Dataset Doctor-filtered demonstrations.

Implemented:
- Shared episode-level train/validation/test split.
- Clean validation and test data for all policies.
- Identical MLP architecture and random seed.
- Training-only feature normalization.
- Validation-based checkpoint selection.
- Held-out action prediction evaluation.
- Clean, corrupted and filtered policy comparison.

Metrics:
- Mean squared error.
- Mean absolute error.
- Root mean squared error.

Artifacts:
- clean_policy.joblib
- corrupted_policy.joblib
- filtered_policy.joblib
- day27_report.json

Evaluation scope:
Offline low-dimensional action prediction.
No claim of closed-loop simulation performance.


## Production Release Gate

Implemented a policy-controlled release candidate builder for robotics datasets.

### Release policy

- Minimum quality score: 75
- Manual-review episodes are quarantined.
- Timestamp validation failures are quarantined.
- Frame-index integrity failures are quarantined.
- Invalid numeric state/action measurements are quarantined.
- Critical integrity failures override numerical quality scores.

### Release verification

The release gate checks:

- Every episode receives exactly one destination.
- Input and output episode counts match.
- Input rows are conserved.
- No critical or manual-review episode enters the processed dataset.

### Artifacts

- `src/dataset_doctor/release/gate.py`
- `scripts/build_release_candidate.py`
- `tests/test_release_gate.py`
- `datasets/day28_release/pusht/release_gate_report.json`

The output is a per-episode Parquet release candidate. It copies
`meta/info.json` when available, but does not reconstruct complete
LeRobot episode metadata or video references.

A passing release gate verifies policy enforcement and data
conservation; it does not prove that undetected defects are absent.


## Unified Production CLI

Dataset Doctor now provides a unified command-line interface for
orchestrating its existing robotics data-engineering workflows.

### Commands

| Command | Purpose |
|---|---|
| `dd health` | Check project health |
| `dd validate` | Run deterministic validation |
| `dd score` | Calculate episode quality scores |
| `dd filter` | Filter and quarantine episodes |
| `dd release` | Build a production release candidate |
| `dd create-version` | Create a content-addressed release |
| `dd verify-version` | Verify a dataset manifest |
| `dd compare-versions` | Compare dataset versions |
| `dd pipeline` | Run quality scoring and release construction |

### Engineering features

- Centralized command interface.
- Structured logging.
- Consistent error handling.
- Propagation of subprocess exit codes.
- Configurable dataset and report paths.
- Sequential pipeline execution.
- Existing validation and release engines reused without duplication.

### Example

```bash
python scripts/dd.py pipeline \
  --dataset experiments/fault_detection/injected_dataset \
  --quality-report reports/day29_pipeline_quality.json \
  --output datasets/day29_pipeline_release/pusht \
  --minimum-score 75
```

The pipeline stops on failure and does not report success before
both stages complete.

### Limitations

The deterministic validation command currently retains the
configuration of the original validation script. The CLI
orchestrates existing tools; it does not yet provide a complete
configuration system or a fully self-contained LeRobot rebuild.


# Dataset Doctor — Robotics Dataset Quality Intelligence

Dataset Doctor is an end-to-end robotics data-engineering platform
for inspecting, validating, analyzing, filtering, versioning and
releasing robot demonstration datasets.

The project uses the LeRobot PushT dataset to demonstrate a
reproducible data-quality workflow.

## Core capabilities

- LeRobot dataset ingestion and structural inspection.
- Timestamp, frame-index and numeric-value validation.
- Frozen sensor and robot state/action discontinuity detection.
- Video integrity analysis and episode-level synchronization.
- Statistical and Isolation Forest anomaly detection.
- Multimodal feature extraction and anomaly explainability.
- Controlled data corruption and detection benchmarking.
- Evidence-based threshold calibration.
- Episode quality scoring and quarantine.
- SHA-256 content-addressed dataset versioning.
- Dataset version comparison.
- DuckDB and Pandas analytics benchmarking.
- Parallel-processing and resource profiling.
- PushT behavior-cloning model training.
- Raw, corrupted and filtered data comparisons.
- Policy-controlled production release gate.
- Unified command-line interface.

## Technology

- Python
- NumPy
- Pandas
- PyArrow / Parquet
- DuckDB
- scikit-learn
- PyAV
- PyTorch is not required by the current MLP baseline.
- pytest
- Typer (where used by the existing project CLI)
- Git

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

## Project documentation

- `docs/DEMO.md` — reproducible demonstration.
- `docs/FINAL_TECHNICAL_REPORT.md` — experimental results and limitations.
- `reports/` — benchmark and experiment reports.
- `tests/` — automated tests.

## Experimental results

The recorded PushT experiments demonstrated:

- Approximately 4.05x DuckDB speed advantage over Pandas in the
  benchmark.
- Correct aggregate results across sequential and parallel
  analytics implementations.
- Resource and performance trade-off measurements.
- Six deliberately injected fault cases detected in the
  original fault-detection benchmark.
- Offline behavior-cloning performance substantially better
  than a mean-action baseline.
- A policy-controlled release gate with episode and row
  conservation checks.

These measurements are workload-specific and are not universal
performance claims.

## Engineering limitations

- False-positive reduction remains an area for improvement.
- The release output is not yet a fully reconstructed LeRobot
  dataset with complete video and episode metadata.
- Behavior cloning is an offline state-to-action baseline,
  not a closed-loop visual robotics evaluation.
- Larger datasets and additional robot embodiments are needed
  to establish general scalability.

This generates a final project audit and technical report.


Note: Episode-level matching currently requires a video segment
corresponding to the selected episode. Chunk-level video metadata
mapping is a planned extension.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| NumPy | Numerical analysis |
| Pandas | Data processing |
| PyArrow | Parquet ingestion |
| DuckDB | Analytical queries |
| Scikit-learn | Planned anomaly detection |
| Matplotlib | Data visualization |
| Pytest | Automated testing |
| Typer | Command-line interface |
| Rich | Terminal reporting |
| Hugging Face Hub | Dataset access |

## Project Structure

```text
dataset-doctor/
│
├── datasets/
│   ├── raw/
│   ├── processed/
│   └── quarantine/
│
├── src/dataset_doctor/
│   ├── ingestion/
│   │   ├── hub.py
│   │   └── inspector.py
│   │
│   ├── validators/
│   │   ├── timestamps.py
│   │   ├── frames.py
│   │   ├── values.py
│   │   ├── schema.py
│   │   ├── sensors.py
│   │   ├── discontinuities.py
│   │   ├── synchronization.py
│   │   └── runner.py
│   │
│   ├── anomaly/
│   ├── scoring/
│   ├── fault_injection/
│   ├── release/
│   ├── monitoring/
│   ├── config.py
│   ├── logging_config.py
│   └── cli.py
│
├── tests/
├── experiments/
│   └── fault_detection/
├── scripts/
├── benchmarks/
├── reports/
├── configs/
├── README.md
└── pyproject.toml
```

## Dataset

The initial implementation uses the public **LeRobot PushT dataset**.

Dataset source: https://huggingface.co/datasets/lerobot/pusht

A downloaded Parquet shard contains robot state observations, actions, episode indices, frame indices, timestamps, and task-related information.

The current local sample includes:

- 25,650 rows
- 26 Parquet row groups
- Two-dimensional observation state
- Two-dimensional action vectors
- Episode and frame identifiers
- Timestamp information

These figures describe the inspected Parquet shard, not necessarily the entire dataset.

## Running the Project

Clone the repository:

```bash
git clone https://github.com/dineshkrishnakumarkaushik2006-netizen/dataset-doctor.git

cd dataset-doctor
```

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Install the project:

```bash
pip install -e ".[dev]"
```

Run the tests:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -v
```

Run dataset validation:

```bash
python scripts/run_validation.py
```

Run synchronization diagnostics:

```bash
python experiments/fault_detection/synchronization_demo.py
```

Inspect the downloaded dataset:

```bash
python scripts/explore_parquet.py
```

## Long-Term Objective

The goal is to evolve Dataset Doctor into a robotics data quality intelligence platform that can:

1. Ingest large robotics datasets.
2. Validate structured and multimodal sensor streams.
3. Detect corrupted demonstrations and anomalous robot behaviour.
4. Measure dataset quality at episode and dataset levels.
5. Identify synchronization problems across sensors.
6. Quarantine unreliable demonstrations.
7. Track dataset versions and quality changes.
8. Produce training-ready datasets.
9. Measure how data quality affects downstream robotics model performance.
