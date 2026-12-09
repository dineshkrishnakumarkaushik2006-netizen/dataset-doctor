
import argparse
from pathlib import Path

from scripts.dd import (
    ROOT,
    build_parser,
    command_health,
    run_script,
)


def test_cli_help_and_parser():
    parser = build_parser()

    args = parser.parse_args(["health"])

    assert args.command == "health"
    assert callable(args.func)


def test_all_commands_are_registered():
    parser = build_parser()

    expected = {
        "health",
        "validate",
        "score",
        "filter",
        "release",
        "create-version",
        "verify-version",
        "compare-versions",
        "pipeline",
    }

    registered = set(
        parser._subparsers._group_actions[0].choices
    )

    assert expected.issubset(registered)


def test_health_check_passes():
    args = argparse.Namespace()

    assert command_health(args) == 0


def test_missing_script_returns_error(tmp_path, monkeypatch):
    import scripts.dd as cli

    monkeypatch.setattr(cli, "SCRIPTS", tmp_path)

    result = run_script("missing_script.py")

    assert result == 2


def test_script_failure_propagates(tmp_path, monkeypatch):
    import scripts.dd as cli

    script = tmp_path / "failure.py"
    script.write_text(
        "raise SystemExit(7)",
        encoding="utf-8",
    )

    monkeypatch.setattr(cli, "SCRIPTS", tmp_path)

    result = run_script("failure.py")

    assert result == 7


def test_default_release_command():
    parser = build_parser()

    args = parser.parse_args(["release"])

    assert args.minimum_score == 75.0
    assert args.output == ROOT / "datasets/day29_release/pusht"


def test_verify_version_requires_manifest():
    parser = build_parser()

    try:
        parser.parse_args(["verify-version"])
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError(
            "Manifest argument should be required."
        )
