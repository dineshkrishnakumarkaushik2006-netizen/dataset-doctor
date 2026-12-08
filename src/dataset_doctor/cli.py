
import typer
from rich.console import Console
from rich.table import Table

from dataset_doctor.config import load_config
from dataset_doctor.logging_config import setup_logging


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
