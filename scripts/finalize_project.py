
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
DOCS_DIR = ROOT / "docs"

AUDIT_JSON = REPORT_DIR / "final_project_audit.json"
AUDIT_MARKDOWN = DOCS_DIR / "FINAL_TECHNICAL_REPORT.md"

REQUIRED_FILES = [
    "scripts/dd.py",
    "scripts/build_release_candidate.py",
    "scripts/evaluate_corruption_impact.py",
    "src/dataset_doctor/release/gate.py",
    "src/dataset_doctor/release/versioning.py",
    "src/dataset_doctor/release/comparison.py",
    "src/dataset_doctor/analytics/duckdb_engine.py",
    "src/dataset_doctor/analytics/parallel_engine.py",
    "src/dataset_doctor/analytics/resource_monitor.py",
    "src/dataset_doctor/training/behavior_cloning.py",
    "src/dataset_doctor/training/data_comparison.py",
]

IMPORTANT_ARTIFACTS = [
    "reports/day22_parquet_benchmark.json",
    "reports/day23_parallel_benchmark.json",
    "reports/day24_resource_profile.json",
    "reports/day27_corrupted_quality.json",
    "reports/day27_corruption_impact.json",
    "datasets/day28_release/pusht/release_gate_report.json",
    "releases/pusht/a6b51701eb67bc72200768280d2fa45bf44646408b4fb4d596ad2385d2711016/manifest.json",
]


def run_command(command: list[str]) -> dict[str, Any]:
    """Run a command and capture its output."""

    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            env={
                **os.environ,
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            },
        )

        return {
            "command": command,
            "return_code": result.returncode,
            "stdout": result.stdout[-12000:],
            "stderr": result.stderr[-12000:],
            "passed": result.returncode == 0,
        }

    except OSError as exc:
        return {
            "command": command,
            "return_code": None,
            "stdout": "",
            "stderr": str(exc),
            "passed": False,
        }


def check_paths(paths: list[str]) -> list[dict[str, Any]]:
    results = []

    for relative_path in paths:
        path = ROOT / relative_path

        results.append({
            "path": relative_path,
            "exists": path.exists(),
            "is_file": path.is_file(),
            "is_directory": path.is_dir(),
        })

    return results


def load_json_if_available(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        return data if isinstance(data, dict) else None

    except (OSError, json.JSONDecodeError):
        return None


def inspect_release_gate() -> dict[str, Any]:
    path = ROOT / (
        "datasets/day28_release/pusht/release_gate_report.json"
    )

    report = load_json_if_available(path)

    if report is None:
        return {
            "available": False,
            "passed": False,
            "reason": "Release report missing or invalid JSON.",
        }

    verification = report.get("verification", {})
    summary = report.get("summary", {})

    passed = (
        report.get("release_status") == "PASS"
        and verification.get("integrity_passed") is True
        and verification.get("critical_leaks") == []
        and summary.get("rows_conserved") is True
        and summary.get("episodes_conserved") is True
    )

    return {
        "available": True,
        "passed": passed,
        "release_status": report.get("release_status"),
        "summary": summary,
        "verification": verification,
    }


def inspect_manifest() -> dict[str, Any]:
    path = ROOT / (
        "releases/pusht/"
        "a6b51701eb67bc72200768280d2fa45bf44646408b4fb4d596ad2385d2711016/"
        "manifest.json"
    )

    manifest = load_json_if_available(path)

    if manifest is None:
        return {
            "available": False,
            "reason": "Day 20 manifest missing or invalid JSON.",
        }

    return {
        "available": True,
        "version_id": manifest.get("version_id"),
        "dataset_name": manifest.get("dataset_name"),
        "episode_count": manifest.get("episode_count"),
        "row_count": manifest.get("row_count"),
        "file_count": len(manifest.get("files", [])),
    }


def inspect_git() -> dict[str, Any]:
    branch = run_command(["git", "branch", "--show-current"])
    status = run_command(["git", "status", "--short"])
    commit = run_command(["git", "rev-parse", "HEAD"])

    return {
        "branch": branch.get("stdout", "").strip(),
        "commit": commit.get("stdout", "").strip(),
        "working_tree": status.get("stdout", "").strip().splitlines(),
        "commands_passed": (
            branch["passed"]
            and status["passed"]
            and commit["passed"]
        ),
    }


def build_markdown(report: dict[str, Any]) -> str:
    tests = report["tests"]
    release = report["release_gate"]
    manifest = report["version_manifest"]

    lines = [
        "# Dataset Doctor — Final Technical Report",
        "",
        f"**Generated:** {report['generated_at']}",
        "",
        "## 1. Project objective",
        "",
        "Dataset Doctor is a robotics dataset quality and release "
        "engineering platform. It processes robot demonstration "
        "data, detects data-quality problems, evaluates anomalies, "
        "scores episodes, manages dataset releases and evaluates "
        "the effect of data quality on behavior-cloning training.",
        "",
        "## 2. Implemented capabilities",
        "",
        "| Area | Implementation |",
        "|---|---|",
        "| Ingestion | LeRobot dataset sample ingestion and inspection |",
        "| Validation | Timestamp, frame, numeric, sensor and discontinuity checks |",
        "| Video | Video integrity and episode synchronization |",
        "| Anomaly detection | Statistical features and Isolation Forest |",
        "| Explainability | Feature-level anomaly explanations |",
        "| Fault evaluation | Controlled corruption and detection benchmarking |",
        "| Quality governance | Episode scoring, filtering and quarantine |",
        "| Versioning | SHA-256 content-addressed dataset manifests |",
        "| Analytics | DuckDB, Pandas and parallel processing comparisons |",
        "| Resource profiling | Wall time, CPU time and peak memory measurements |",
        "| Model evaluation | PushT state-to-action behavior cloning |",
        "| Release management | Policy-controlled release gate |",
        "| Interface | Unified command-line orchestration |",
        "",
        "## 3. Automated test results",
        "",
        f"- Command: `{tests['command']}`",
        f"- Passed: **{tests['passed']}**",
        f"- Exit code: `{tests['return_code']}`",
        "",
        "The test count is intentionally taken from the actual "
        "execution output rather than assumed.",
        "",
        "## 4. Release-gate evidence",
        "",
    ]

    if release.get("available"):
        summary = release.get("summary", {})
        lines.extend([
            f"- Release status: **{release.get('release_status')}**",
            f"- Accepted episodes: {summary.get('accepted_episodes')}",
            f"- Quarantined episodes: {summary.get('quarantined_episodes')}",
            f"- Input rows: {summary.get('input_rows')}",
            f"- Processed rows: {summary.get('processed_rows')}",
            f"- Quarantined rows: {summary.get('quarantined_rows')}",
            f"- Integrity verification: **{release.get('passed')}**",
        ])
    else:
        lines.append("- Day 28 release report was not available.")

    lines.extend([
        "",
        "## 5. Dataset version evidence",
        "",
    ])

    if manifest.get("available"):
        lines.extend([
            f"- Version ID: `{manifest.get('version_id')}`",
            f"- Dataset: {manifest.get('dataset_name')}",
            f"- Episodes: {manifest.get('episode_count')}",
            f"- Rows: {manifest.get('row_count')}",
            f"- Files hashed: {manifest.get('file_count')}",
        ])
    else:
        lines.append("- Day 20 manifest was not available.")

    lines.extend([
        "",
        "## 6. Benchmark findings",
        "",
        "Previously recorded experiments on the PushT sample showed:",
        "",
        "- Day 22: DuckDB was approximately 4.05x faster than Pandas "
        "in the recorded Parquet analytics benchmark.",
        "- Day 23: parallel DuckDB processing was slower than "
        "sequential DuckDB for this small-file workload.",
        "- Day 24: sequential DuckDB had lower wall time than Pandas "
        "and the parallel configuration; Pandas had lower measured "
        "peak process memory.",
        "",
        "These are workload-specific measurements, not universal "
        "performance guarantees.",
        "",
        "## 7. Behavior-cloning evaluation",
        "",
        "The PushT experiments trained a state-to-action MLP policy "
        "and compared clean, corrupted and filtered dataset variants.",
        "",
        "Day 26 showed that the original filtering run retained all "
        "206 episodes, so raw and filtered policy results were equal.",
        "",
        "Day 27 demonstrated the controlled-corruption workflow, "
        "but its first filtered comparison used a dataset generated "
        "before the corrected quality report was applied. Therefore, "
        "that experiment does not establish a filtering benefit.",
        "",
        "Do not claim that filtering improved model performance "
        "without rerunning the comparison using a genuinely filtered "
        "training set and an identical clean held-out evaluation set.",
        "",
        "## 8. Known limitations",
        "",
        "1. The Day 28 release builder writes per-episode Parquet "
        "files and copies basic dataset information, but does not "
        "reconstruct a complete LeRobot dataset with remapped episode "
        "metadata and video references.",
        "2. Some validators produce false positives on natural robot "
        "motion. Threshold calibration and precision/recall "
        "improvements remain important.",
        "3. Video integrity heuristics can confuse legitimate static "
        "scenes with frozen frames.",
        "4. The behavior-cloning experiment is an offline "
        "state-to-action baseline, not a full image-conditioned "
        "closed-loop robotics evaluation.",
        "5. Performance results are based on the tested PushT sample "
        "and should be repeated on larger datasets.",
        "",
        "## 9. Reproducibility",
        "",
        "Run the project test suite:",
        "",
        "```bash",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q",
        "```",
        "",
        "Check the unified CLI:",
        "",
        "```bash",
        "python scripts/dd.py --help",
        "python scripts/dd.py health",
        "```",
        "",
        "## 10. Final audit",
        "",
        f"- Required source files present: "
        f"{report['source_files_passed']}",
        f"- Important experiment artifacts present: "
        f"{report['artifacts_passed']}",
        f"- Release gate verified: {release.get('passed')}",
        f"- Project audit status: **{report['audit_status']}**",
        "",
        "## 11. Conclusion",
        "",
        "Dataset Doctor demonstrates an end-to-end robotics data "
        "engineering workflow: ingestion, multimodal validation, "
        "anomaly analysis, quality governance, versioning, "
        "performance measurement, model evaluation and release "
        "orchestration. Its strongest evidence is the integrated "
        "engineering workflow and measured experiments, alongside "
        "explicitly documented limitations.",
        "",
    ])

    return "\n".join(lines)


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    print("\nDATASET DOCTOR — FINAL PROJECT AUDIT")
    print("=" * 65)

    print("\n1. Running complete automated test suite...")

    tests = run_command([
        sys.executable,
        "-m",
        "pytest",
        "-q",
    ])

    print(tests["stdout"])
    if tests["stderr"]:
        print(tests["stderr"])

    print("\n2. Checking required source files...")

    source_checks = check_paths(REQUIRED_FILES)

    for item in source_checks:
        status = "OK" if item["exists"] else "MISSING"
        print(f"[{status}] {item['path']}")

    print("\n3. Checking important experiment artifacts...")

    artifact_checks = check_paths(IMPORTANT_ARTIFACTS)

    for item in artifact_checks:
        status = "OK" if item["exists"] else "MISSING"
        print(f"[{status}] {item['path']}")

    print("\n4. Inspecting Day 28 release gate...")

    release = inspect_release_gate()
    print(json.dumps(release, indent=2, default=str))

    print("\n5. Inspecting Day 20 version manifest...")

    manifest = inspect_manifest()
    print(json.dumps(manifest, indent=2, default=str))

    print("\n6. Inspecting Git state...")

    git = inspect_git()
    print(json.dumps(git, indent=2, default=str))

    source_passed = all(
        item["exists"] for item in source_checks
    )

    artifacts_passed = all(
        item["exists"] for item in artifact_checks
    )

    audit_passed = (
        tests["passed"]
        and source_passed
        and artifacts_passed
        and release.get("passed", False)
        and manifest.get("available", False)
        and git["commands_passed"]
    )

    report = {
        "project": "Dataset Doctor",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "audit_status": "PASS" if audit_passed else "INCOMPLETE",
        "tests": tests,
        "source_files": source_checks,
        "artifacts": artifact_checks,
        "source_files_passed": source_passed,
        "artifacts_passed": artifacts_passed,
        "release_gate": release,
        "version_manifest": manifest,
        "git": git,
    }

    AUDIT_JSON.write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )

    AUDIT_MARKDOWN.write_text(
        build_markdown(report),
        encoding="utf-8",
    )

    print("\nFINAL AUDIT RESULT")
    print("=" * 65)
    print(report["audit_status"])

    print(f"\nJSON report: {AUDIT_JSON.relative_to(ROOT)}")
    print(f"Technical report: {AUDIT_MARKDOWN.relative_to(ROOT)}")

    return 0 if audit_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
