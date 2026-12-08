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

### 1. Dataset Ingestion and Inspection
- Download sample datasets from Hugging Face.
- Inspect LeRobot dataset directory structures.
- Identify metadata, Parquet shards, and video directories.
- Read Parquet schemas and sample records using PyArrow.

### 2. Dataset Exploration
- Inspect dataset schemas and episode structure.
- Analyze timestamps and frame indices.
- Examine numerical feature distributions.
- Generate exploratory reports and visualizations.

### 3. Structural Validation
- Required-column validation.
- Missing and invalid numeric value detection.
- NaN and infinity detection.
- Frame-index validation.
- Duplicate and missing frame detection.

### 4. Timestamp Validation
- Detect duplicate timestamps.
- Detect non-finite timestamps.
- Detect timestamps moving backwards.
- Identify irregular timestamp intervals when an expected frame rate is provided.

### 5. Frozen Sensor Detection
- Detect consecutive repeated sensor readings.
- Identify potentially frozen dimensions in multi-dimensional signals.
- Report affected frame ranges and frozen values.

### 6. State and Action Discontinuity Detection
- Detect unusually large changes between consecutive observations.
- Identify sudden action-space discontinuities.
- Use robust median and MAD-based thresholds.
- Report suspicious transitions with frame-level information.

### 7. Timestamp Synchronization Diagnostics
- Compare timestamps between reference and secondary streams.
- Identify timestamp misalignment.
- Calculate median and maximum synchronization error.
- Estimate clock drift using linear regression.
- Report potentially misaligned samples.

**Note:** Synchronization currently operates on timestamp arrays. Actual video-frame extraction, one-to-one frame matching, and dropped-frame analysis are still under development.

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
| Pytest | Automated testing
