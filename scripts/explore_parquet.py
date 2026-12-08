
from pathlib import Path

import pyarrow.parquet as pq


DATASET_PATH = Path("datasets/raw/pusht")

parquet_files = sorted(
    (DATASET_PATH / "data").rglob("*.parquet")
)

if not parquet_files:
    raise FileNotFoundError("No Parquet data files found")

file_path = parquet_files[0]

print("=" * 60)
print("DATASET PARQUET EXPLORER")
print("=" * 60)

parquet = pq.ParquetFile(file_path)

print("\nFILE:", file_path)
print("ROWS:", parquet.metadata.num_rows)
print("ROW GROUPS:", parquet.metadata.num_row_groups)

print("\nSCHEMA:")
print(parquet.schema_arrow)

print("\nFIRST FIVE ROWS:")

batch = next(
    parquet.iter_batches(batch_size=5),
    None,
)

if batch is not None:
    print(batch.to_pandas().to_string(index=False))

print("\nEXPLORATION COMPLETE")
