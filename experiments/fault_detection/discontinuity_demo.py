
import numpy as np

from dataset_doctor.validators.discontinuities import (
    validate_discontinuities,
)


# Simulate a robot moving smoothly.
frames = np.arange(30)

positions = np.column_stack([
    100 + frames * 2,
    150 + frames * 1.5,
])

# Inject a sudden corrupted position.
positions[15] = [450, 450]

print("=" * 60)
print("DATASET DOCTOR - DISCONTINUITY FAULT INJECTION")
print("=" * 60)

issues = validate_discontinuities(
    values=positions,
    feature_name="observation.state",
    frame_indices=frames,
)

print(f"\nInjected faults: 1")
print(f"Detected issues: {len(issues)}")

for issue in issues:
    print("\nDETECTED ISSUE")
    for key, value in issue.items():
        print(f"{key}: {value}")

print("\n" + "=" * 60)
