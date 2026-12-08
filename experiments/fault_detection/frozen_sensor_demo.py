
import numpy as np

from dataset_doctor.validators.sensors import (
    validate_sensor_signal,
)


# Simulate a moving two-dimensional robot state.
rng = np.random.default_rng(42)

x = np.linspace(100, 150, 30)
y = np.linspace(200, 230, 30)

healthy_signal = np.column_stack([x, y])

# Inject a fault: freeze the second dimension.
corrupted_signal = healthy_signal.copy()
corrupted_signal[10:25, 1] = corrupted_signal[10, 1]

issues = validate_sensor_signal(
    corrupted_signal,
    feature_name="simulated_robot_state",
    frame_indices=np.arange(30),
    min_run_length=10,
)

print("=" * 55)
print("FROZEN SENSOR FAULT INJECTION DEMO")
print("=" * 55)

print("Total frames:", len(corrupted_signal))
print("Injected fault: dimension 1 frozen")
print("Detected issues:", len(issues))

for issue in issues:
    print(issue)
