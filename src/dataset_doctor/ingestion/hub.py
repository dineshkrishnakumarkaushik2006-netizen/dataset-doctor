
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def download_dataset_sample(
    repo_id: str,
    destination: str,
) -> list[Path]:
    """Download metadata and one data shard from a Hugging Face dataset."""

    destination_path = Path(destination).resolve()
    destination_path.mkdir(parents=True, exist_ok=True)

    api = HfApi()

    print(f"Discovering dataset: {repo_id}")

    files = api.list_repo_files(
        repo_id=repo_id,
        repo_type="dataset",
    )

    selected = []

    # Essential dataset metadata
    for filename in (
        "meta/info.json",
        "meta/stats.json",
        "meta/tasks.parquet",
        "meta/tasks.jsonl",
        "meta/episodes.jsonl",
    ):
        if filename in files:
            selected.append(filename)

    # Select one episode metadata shard
    episode_files = sorted(
        f for f in files
        if f.startswith("meta/episodes/") and f.endswith(".parquet")
    )

    if episode_files:
        selected.append(episode_files[0])

    # Select one data shard
    data_files = sorted(
        f for f in files
        if f.startswith("data/") and f.endswith(".parquet")
    )

    if data_files:
        selected.append(data_files[0])

    if not data_files:
        raise RuntimeError(
            "No Parquet data shard found. "
            "Dataset may use a different format."
        )

    selected = list(dict.fromkeys(selected))

    print(f"Selected {len(selected)} files")

    downloaded = []

    for filename in selected:
        print(f"Downloading: {filename}")

        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            local_dir=str(destination_path),
        )

        downloaded.append(Path(local_path))

    print("Dataset sample download complete.")

    return downloaded
