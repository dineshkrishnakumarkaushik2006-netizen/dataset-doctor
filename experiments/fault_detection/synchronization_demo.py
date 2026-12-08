
import numpy as np

from dataset_doctor.validators.synchronization import (
    validate_stream_alignment,
)


# Simulated robot-state timestamps at 10 Hz.
reference_timestamps = np.arange(0, 10, 0.1)

# Simulated camera clock:
# - 5 ms constant offset
# - 50 ppm gradual clock drift
camera_timestamps = (
    reference_timestamps
    + 0.005
    + reference_timestamps * 0.00005
)

# Inject an additional 80 ms timing error
# into the second half of the camera stream.
camera_timestamps[50:] += 0.08

print("=" * 65)
print("DATASET DOCTOR - MULTIMODAL SYNCHRONIZATION TEST")
print("=" * 65)

print(f"Robot samples: {len(reference_timestamps)}")
print(f"Camera samples: {len(camera_timestamps)}")
print("Injected clock offset: 5 ms")
print("Injected gradual drift: 50 ppm")
print("Injected timing fault: 80 ms")

issues = validate_stream_alignment(
    reference_timestamps=reference_timestamps,
    stream_timestamps=camera_timestamps,
    stream_name="camera",
    tolerance_seconds=0.02,
)

for issue in issues:

    if issue["type"] == "timestamp_misalignment":
        continue

    print("\nSYNCHRONIZATION SUMMARY")

    for key, value in issue.items():
        print(f"{key}: {value}")

misaligned = [
    issue for issue in issues
    if issue["type"] == "timestamp_misalignment"
]

print(f"\nMisaligned samples: {len(misaligned)}")

if misaligned:
    print("\nFIRST DETECTED MISALIGNMENT")

    for key, value in misaligned[0].items():
        print(f"{key}: {value}")

print("\n" + "=" * 65)
