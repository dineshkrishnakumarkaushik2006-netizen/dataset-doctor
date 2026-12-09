
# Dataset Doctor — Technical Demonstration

## Prerequisites

- Python 3.10+
- Linux or Ubuntu environment
- Git
- Project dependencies installed
- A downloaded LeRobot PushT sample

## 1. Activate the environment

```bash
cd ~/projects/dataset-doctor
source .venv/bin/activate
```

## 2. Inspect the command-line interface

```bash
python scripts/dd.py --help
python scripts/dd.py health
```

## 3. Run automated tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

## 4. Run dataset validation

```bash
python scripts/dd.py validate
```

## 5. Run quality scoring

```bash
python scripts/dd.py score \
  --dataset experiments/fault_detection/injected_dataset \
  --output reports/demo_quality.json
```

## 6. Build a release candidate

```bash
python scripts/dd.py release \
  --dataset experiments/fault_detection/injected_dataset \
  --quality-report reports/demo_quality.json \
  --output datasets/demo_release/pusht \
  --minimum-score 75
```

## 7. Inspect the release decision

```bash
python - <<'PY'
import json

path = "datasets/demo_release/pusht/release_gate_report.json"

with open(path) as f:
    report = json.load(f)

print("Release:", report["release_status"])
print(json.dumps(report["summary"], indent=2))
print(json.dumps(report["verification"], indent=2))
PY
```

## 8. Verify a content-addressed dataset version

Use an existing version manifest:

```bash
python scripts/dd.py verify-version \
  --dataset datasets/filtered/pusht \
  --manifest releases/pusht/a6b51701eb67bc72200768280d2fa45bf44646408b4fb4d596ad2385d2711016/manifest.json
```

## 9. Run the final project audit

```bash
python scripts/finalize_project.py
```

## Important interpretation

A successful release means the configured release policy was enforced and the output passed its integrity checks. It does not establish that all possible data defects have been detected.

The benchmark and behavior-cloning reports should be interpreted in the context of their dataset, fault-injection design and evaluation methodology.
