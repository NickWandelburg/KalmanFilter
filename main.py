import numpy as np
import matplotlib.pyplot as plt

position = 0.0  # meters
velocity = 10.0  # meters per second

# The hidden state is [position, velocity], and we track its uncertainty with a covariance matrix.
state = np.array([position, velocity], dtype=float)
P = np.diag([0.5, 0.5])  # initial covariance for position and velocity

# Example measurements for position and velocity at each time step.
position_observations = np.array([8, 19, 30, 41, 52], dtype=float)
velocity_observations = np.array([10, 9, 11, 8, 12], dtype=float)
measurements = np.column_stack([position_observations, velocity_observations])

# Noise assumptions: measurement noise is non-zero, while process noise is assumed negligible here.
R = np.diag([0.5, 0.5])  # measurement noise covariance
Q = np.zeros((2, 2), dtype=float)  # process noise covariance

# State transition model: position evolves by velocity over one time step.
dt = 1.0  # seconds
F = np.array([[1.0, dt], [0.0, 1.0]], dtype=float)
H = np.eye(2, dtype=float)  # measurement model: we directly observe both state components


def predict(x: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Predict the next state using the motion model.
    x_pred = F @ x
    # Propagate uncertainty forward through the same motion model.
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred


def update(x_pred: np.ndarray, P_pred: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Compute the innovation covariance before correcting the estimate.
    S = H @ P_pred @ H.T + R
    # Kalman gain balances model confidence against measurement confidence.
    K = P_pred @ np.linalg.inv(S)
    # Innovation is the difference between the observed measurement and the predicted measurement.
    y = z - H @ x_pred
    # Correct the predicted state with the new measurement.
    x_upd = x_pred + K @ y
    # Reduce uncertainty after incorporating the measurement.
    P_upd = (np.eye(2) - K @ H) @ P_pred
    return x_upd, P_upd


def plot_states(states: np.ndarray):
    plt.plot(states[:, 0], states[:, 1], 'bo-')
    plt.xlabel('Position (m)')
    plt.ylabel('Velocity (m/s)')
    plt.title('Kalman Filter State Estimate')
    plt.grid(True)
    plt.show()

states = np.empty((len(measurements), 2), dtype=float)
for idx, measurement in enumerate(measurements):
    # First, predict the next state and its uncertainty.
    state, P = predict(state, P)
    # Then use the measurement to correct the estimate.
    state, P = update(state, P, measurement)
    print(f"Position: {state[0]:.4f} meters, Velocity: {state[1]:.4f} m/s")
    states[idx] = state

# Plot the filtered trajectory over time.
plot_states(states)
