
import typer
from rich.console import Console
from rich.table import Table

from dataset_doctor.config import load_config
from dataset_doctor.logging_config import setup_logging

from pathlib import Path

from dataset_doctor.ingestion.hub import download_dataset_sample
from dataset_doctor.ingestion.inspector import inspect_dataset


app = typer.Typer(
    name="dataset-doctor",
    help="Robotics Dataset Quality Intelligence Platform",
)

console = Console()
logger = setup_logging()


@app.command()
def info():
    """Display Dataset Doctor platform information."""

    config = load_config()

    table = Table(title="Dataset Doctor")

    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Platform", config["project"]["name"])
    table.add_row("Version", config["project"]["version"])
    table.add_row("Status", "Development initialized")
    table.add_row("Engine", "Python")

    console.print(table)

    logger.info("Platform information requested")


@app.command()
def health():
    """Check the local project environment."""

    import numpy
    import pandas
    import pyarrow
    import duckdb
    import sklearn

    dependencies = {
        "NumPy": numpy.__version__,
        "Pandas": pandas.__version__,
        "PyArrow": pyarrow.__version__,
        "DuckDB": duckdb.__version__,
        "Scikit-learn": sklearn.__version__,
    }

    table = Table(title="Environment Health Check")
    table.add_column("Dependency")
    table.add_column("Version")
    table.add_column("Status")

    for name, version in dependencies.items():
        table.add_row(name, version, "[green]Available[/green]")

    console.print(table)
    logger.info("Environment health check completed")


if __name__ == "__main__":
    app()

@app.command()
def download_sample(
    repo_id: str = "lerobot/pusht",
    destination: str = "datasets/raw/pusht",
):
    """Download selected metadata and a Parquet sample."""

    try:
        files = download_dataset_sample(
            repo_id=repo_id,
            destination=destination,
        )

        console.print(
            f"[green]Downloaded {len(files)} files successfully.[/green]"
        )

    except Exception as error:
        logger.exception("Dataset download failed")
        console.print(f"[red]Download failed: {error}[/red]")
        raise typer.Exit(code=1)


@app.command()
def inspect(dataset_path: Path):
    """Inspect a local robotics dataset."""

    try:
        report = inspect_dataset(str(dataset_path))

        table = Table(title="Dataset Doctor - Inspection Report")

        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        fields = [
            ("Dataset path", report["path"]),
            ("Format", report["format"]),
            ("Total files", report["file_count"]),
            ("Size (MB)", round(report["size_bytes"] / (1024 ** 2), 2)),
            ("FPS", report["fps"]),
            ("Episodes", report["total_episodes"]),
            ("Frames", report["total_frames"]),
            ("Robot type", report["robot_type"]),
            ("Data shards", report["data_shards"]),
            ("Episode metadata shards", report["episode_metadata_shards"]),
            ("Video files", report["video_count"]),
        ]

        for name, value in fields:
            table.add_row(name, str(value))

        console.print(table)

        console.print("\n[bold]Available features:[/bold]")

        for feature in report["features"]:
            console.print(f"  • {feature}")

        parquet = report["parquet"]

        if parquet:
            console.print("\n[bold]First Parquet shard:[/bold]")
            console.print(f"File: {parquet['file']}")
            console.print(f"Rows: {parquet['rows']}")
            console.print(f"Row groups: {parquet['row_groups']}")

            schema_table = Table(title="Parquet Schema")
            schema_table.add_column("Column")
            schema_table.add_column("Data Type")

            for column in parquet["columns"]:
                schema_table.add_row(
                    column["name"],
                    column["type"],
                )

            console.print(schema_table)

        logger.info("Dataset inspection completed")

    except Exception as error:
        logger.exception("Dataset inspection failed")
        console.print(f"[red]Inspection failed: {error}[/red]")
        raise typer.Exit(code=1)
