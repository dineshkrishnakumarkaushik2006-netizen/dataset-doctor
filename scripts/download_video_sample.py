
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


REPO_ID = "lerobot/pusht"
DESTINATION = Path("datasets/raw/pusht")

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov"}


def main():
    api = HfApi()

    print(f"Searching for video files in {REPO_ID}...")

    files = api.list_repo_files(
        repo_id=REPO_ID,
        repo_type="dataset",
    )

    video_files = sorted(
        filename
        for filename in files
        if Path(filename).suffix.lower() in VIDEO_EXTENSIONS
    )

    if not video_files:
        print("No video files were found in this dataset repository.")
        return

    selected_video = video_files[0]

    print(f"Found {len(video_files)} video file(s).")
    print(f"Downloading one sample: {selected_video}")

    local_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=selected_video,
        repo_type="dataset",
        local_dir=str(DESTINATION),
    )

    print(f"\nDownloaded successfully: {local_path}")


if __name__ == "__main__":
    main()
