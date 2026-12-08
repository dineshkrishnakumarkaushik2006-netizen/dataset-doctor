
import json

import pyarrow as pa
import pyarrow.parquet as pq

from dataset_doctor.ingestion.inspector import inspect_dataset


def test_inspect_lerobot_v3_structure(tmp_path):
    root = tmp_path / "dataset"

    (root / "meta" / "episodes" / "chunk-000").mkdir(
        parents=True
    )

    (root / "data" / "chunk-000").mkdir(
        parents=True
    )

    info = {
        "fps": 30,
        "total_episodes": 2,
        "total_frames": 100,
        "robot_type": "test_robot",
        "features": {
            "observation.state": {
                "dtype": "float32"
            },
            "action": {
                "dtype": "float32"
            },
        },
    }

    with open(root / "meta" / "info.json", "w") as file:
        json.dump(info, file)

    table = pa.table({
        "episode_index": [0, 0, 1],
        "frame_index": [0, 1, 0],
        "timestamp": [0.0, 0.033, 0.0],
        "action": [1.0, 2.0, 3.0],
    })

    pq.write_table(
        table,
        root / "data" / "chunk-000" / "file-000.parquet",
    )

    report = inspect_dataset(str(root))

    assert report["format"] == "LeRobot v3-style"
    assert report["fps"] == 30
    assert report["total_episodes"] == 2
    assert report["data_shards"] == 1
    assert report["parquet"]["rows"] == 3


def test_invalid_dataset_path(tmp_path):
    invalid_path = tmp_path / "missing"

    try:
        inspect_dataset(str(invalid_path))
        assert False, "Expected FileNotFoundError"
    except FileNotFoundError:
        pass
