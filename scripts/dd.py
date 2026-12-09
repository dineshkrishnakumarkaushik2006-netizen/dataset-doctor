
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
REPORTS = ROOT / "reports"

LOGGER = logging.getLogger("dataset_doctor")


COMMAND_SCRIPTS = {
    "validate": "run_validation.py",
    "score": "score_dataset_quality.py",
    "filter": "filter_dataset.py",
    "release": "build_release_candidate.py",
    "create-version": "create_dataset_version.py",
    "verify-version": "verify_dataset_version.py",
    "compare-versions": "compare_dataset_versions.py",
}


def configure_logging(verbose: bool = False) -> None:
    """Configure consistent CLI logging."""

    level = logging.DEBUG if verbose else logging.INFO

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def run_script(
    script_name: str,
    arguments: list[str] | None = None,
) -> int:
    """Execute an existing project script safely."""

    script_path = SCRIPTS / script_name

    if not script_path.is_file():
        LOGGER.error("Required script not found: %s", script_path)
        return 2

    command = [
        sys.executable,
        str(script_path),
        *(arguments or []),
    ]

    LOGGER.info("Running: %s", script_name)
    LOGGER.debug("Command: %s", command)

    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            check=False,
        )
    except OSError:
        LOGGER.exception("Could not execute %s", script_name)
        return 2

    if result.returncode != 0:
        LOGGER.error(
            "%s failed with exit code %s",
            script_name,
            result.returncode,
        )
        return result.returncode

    LOGGER.info("%s completed successfully.", script_name)
    return 0


def command_health(args: argparse.Namespace) -> int:
    """Check project structure and required files."""

    required_files = [
        ROOT / "pyproject.toml",
        ROOT / "src/dataset_doctor",
        SCRIPTS / "run_validation.py",
        SCRIPTS / "score_dataset_quality.py",
        SCRIPTS / "filter_dataset.py",
        SCRIPTS / "build_release_candidate.py",
        SCRIPTS / "create_dataset_version.py",
        SCRIPTS / "verify_dataset_version.py",
    ]

    missing = [
        str(path.relative_to(ROOT))
        for path in required_files
        if not path.exists()
    ]

    print("\nDATASET DOCTOR — SYSTEM HEALTH")
    print("=" * 55)
    print(f"Project root: {ROOT}")
    print(f"Python:       {sys.version.split()[0]}")
    print(f"Executable:   {sys.executable}")

    if missing:
        print("\nMissing components:")
        for item in missing:
            print(f"  [MISSING] {item}")

        return 2

    print("\nAll required core components are present.")
    print("System health: PASS")

    return 0


def command_validate(args: argparse.Namespace) -> int:
    return run_script("run_validation.py")


def command_score(args: argparse.Namespace) -> int:
    return run_script(
        "score_dataset_quality.py",
        [
            "--dataset",
            str(args.dataset),
            "--output",
            str(args.output),
        ],
    )


def command_filter(args: argparse.Namespace) -> int:
    return run_script(
        "filter_dataset.py",
        [
            "--dataset",
            str(args.dataset),
            "--quality-report",
            str(args.quality_report),
            "--output",
            str(args.output),
            "--minimum-score",
            str(args.minimum_score),
        ],
    )


def command_release(args: argparse.Namespace) -> int:
    command = [
        "--dataset",
        str(args.dataset),
        "--quality-report",
        str(args.quality_report),
        "--output",
        str(args.output),
        "--minimum-score",
        str(args.minimum_score),
    ]

    return run_script(
        "build_release_candidate.py",
        command,
    )


def command_create_version(args: argparse.Namespace) -> int:
    command = [
        "--dataset",
        str(args.dataset),
        "--release-root",
        str(args.release_root),
    ]

    if args.provenance_report:
        command.extend([
            "--provenance-report",
            str(args.provenance_report),
        ])

    return run_script(
        "create_dataset_version.py",
        command,
    )


def command_verify_version(args: argparse.Namespace) -> int:
    return run_script(
        "verify_dataset_version.py",
        [
            "--dataset",
            str(args.dataset),
            "--manifest",
            str(args.manifest),
        ],
    )


def command_compare_versions(args: argparse.Namespace) -> int:
    command = [
        "--manifest-a",
        str(args.manifest_a),
        "--manifest-b",
        str(args.manifest_b),
    ]

    return run_script(
        "compare_dataset_versions.py",
        command,
    )


def command_pipeline(args: argparse.Namespace) -> int:
    """Run quality scoring followed by release construction."""

    LOGGER.info("Starting Dataset Doctor production pipeline.")

    steps = [
        (
            "Quality scoring",
            "score",
            lambda: command_score(
                argparse.Namespace(
                    dataset=args.dataset,
                    output=args.quality_report,
                )
            ),
        ),
        (
            "Production release gate",
            "release",
            lambda: command_release(
                argparse.Namespace(
                    dataset=args.dataset,
                    quality_report=args.quality_report,
                    output=args.output,
                    minimum_score=args.minimum_score,
                )
            ),
        ),
    ]

    for label, _, action in steps:
        LOGGER.info("Pipeline step: %s", label)

        result = action()

        if result != 0:
            LOGGER.error(
                "Pipeline stopped at: %s",
                label,
            )
            return result

    LOGGER.info("Production pipeline completed successfully.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dd",
        description=(
            "Unified command-line interface for Dataset Doctor."
        ),
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    health = subparsers.add_parser(
        "health",
        help="Check project installation and core components.",
    )
    health.set_defaults(func=command_health)

    validate = subparsers.add_parser(
        "validate",
        help="Run deterministic dataset validation.",
    )
    validate.set_defaults(func=command_validate)

    score = subparsers.add_parser(
        "score",
        help="Calculate episode quality scores.",
    )
    score.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "datasets/raw/pusht",
    )
    score.add_argument(
        "--output",
        type=Path,
        default=REPORTS / "day29_quality.json",
    )
    score.set_defaults(func=command_score)

    filtering = subparsers.add_parser(
        "filter",
        help="Filter episodes using a quality report.",
    )
    filtering.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "datasets/raw/pusht",
    )
    filtering.add_argument(
        "--quality-report",
        type=Path,
        default=REPORTS / "day29_quality.json",
    )
    filtering.add_argument(
        "--output",
        type=Path,
        default=ROOT / "datasets/day29_filtered/pusht",
    )
    filtering.add_argument(
        "--minimum-score",
        type=float,
        default=75.0,
    )
    filtering.set_defaults(func=command_filter)

    release = subparsers.add_parser(
        "release",
        help="Build a verified production release candidate.",
    )
    release.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "experiments/fault_detection/injected_dataset",
    )
    release.add_argument(
        "--quality-report",
        type=Path,
        default=REPORTS / "day27_corrupted_quality.json",
    )
    release.add_argument(
        "--output",
        type=Path,
        default=ROOT / "datasets/day29_release/pusht",
    )
    release.add_argument(
        "--minimum-score",
        type=float,
        default=75.0,
    )
    release.set_defaults(func=command_release)

    create_version = subparsers.add_parser(
        "create-version",
        help="Create a content-addressed dataset version.",
    )
    create_version.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "datasets/filtered/pusht",
    )
    create_version.add_argument(
        "--release-root",
        type=Path,
        default=ROOT / "releases/pusht",
    )
    create_version.add_argument(
        "--provenance-report",
        type=Path,
        default=None,
    )
    create_version.set_defaults(func=command_create_version)

    verify_version = subparsers.add_parser(
        "verify-version",
        help="Verify an existing dataset version.",
    )
    verify_version.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "datasets/filtered/pusht",
    )
    verify_version.add_argument(
        "--manifest",
        type=Path,
        required=True,
    )
    verify_version.set_defaults(func=command_verify_version)

    compare_versions = subparsers.add_parser(
        "compare-versions",
        help="Compare two dataset manifests.",
    )
    compare_versions.add_argument(
        "--manifest-a",
        type=Path,
        required=True,
    )
    compare_versions.add_argument(
        "--manifest-b",
        type=Path,
        required=True,
    )
    compare_versions.set_defaults(func=command_compare_versions)

    pipeline = subparsers.add_parser(
        "pipeline",
        help="Run quality scoring and production release.",
    )
    pipeline.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "experiments/fault_detection/injected_dataset",
    )
    pipeline.add_argument(
        "--quality-report",
        type=Path,
        default=REPORTS / "day29_pipeline_quality.json",
    )
    pipeline.add_argument(
        "--output",
        type=Path,
        default=ROOT / "datasets/day29_pipeline_release/pusht",
    )
    pipeline.add_argument(
        "--minimum-score",
        type=float,
        default=75.0,
    )
    pipeline.set_defaults(func=command_pipeline)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    configure_logging(args.verbose)

    try:
        return args.func(args)
    except KeyboardInterrupt:
        LOGGER.error("Operation interrupted by user.")
        return 130
    except Exception:
        LOGGER.exception("Unexpected Dataset Doctor CLI failure.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
