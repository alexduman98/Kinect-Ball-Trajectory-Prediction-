import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

print("Starting sequence creation...")

# Load the raw trajectories
try:
    with open('raw_trajectories.pkl', 'rb') as f:
        all_trajectories = pickle.load(f)
    print(f"Loaded {len(all_trajectories)} trajectories")
except FileNotFoundError:
    print("Error: raw_trajectories.pkl not found. Run 1_data_preparation.py first.")
    exit(1)


# Normalize the trajectories
def normalize_trajectories(trajectories):
    print("Normalizing trajectories...")

    # Find global min and max for positions and velocities
    all_positions = np.vstack([np.array(traj['filtered_positions']) for traj in trajectories])
    all_velocities = np.vstack([np.array(traj['velocities']) for traj in trajectories])

    pos_min = np.min(all_positions, axis=0)
    pos_max = np.max(all_positions, axis=0)
    vel_min = np.min(all_velocities, axis=0)
    vel_max = np.max(all_velocities, axis=0)

    # Ensure we don't have division by zero
    pos_range = pos_max - pos_min
    vel_range = vel_max - vel_min

    # Replace zeros with ones to avoid division by zero
    pos_range[pos_range == 0] = 1
    vel_range[vel_range == 0] = 1

    print("Position range:")
    print(f"  X: {pos_min[0]:.2f} to {pos_max[0]:.2f} meters")
    print(f"  Y: {pos_min[1]:.2f} to {pos_max[1]:.2f} meters")
    print(f"  Z: {pos_min[2]:.2f} to {pos_max[2]:.2f} meters")

    print("Velocity range:")
    print(f"  X: {vel_min[0]:.2f} to {vel_max[0]:.2f} m/s")
    print(f"  Y: {vel_min[1]:.2f} to {vel_max[1]:.2f} m/s")
    print(f"  Z: {vel_min[2]:.2f} to {vel_max[2]:.2f} m/s")

    # Store normalization parameters
    norm_params = {
        'pos_min': pos_min,
        'pos_max': pos_max,
        'vel_min': vel_min,
        'vel_max': vel_max,
        'pos_range': pos_range,
        'vel_range': vel_range
    }

    # Normalize each trajectory
    normalized_trajectories = []
    for traj in trajectories:
        norm_traj = {
            'timestamps': traj['timestamps'],
            'raw_positions': traj['raw_positions'],  # Keep original for reference
            'filtered_positions': (np.array(traj['filtered_positions']) - pos_min) / pos_range,
            'velocities': (np.array(traj['velocities']) - vel_min) / vel_range
        }
        normalized_trajectories.append(norm_traj)

    return normalized_trajectories, norm_params


# Create sequences for RNN training
def create_sequences(trajectories, input_length=10, pred_length=7):
    X = []  #  holds 10 for input
    y = []  # Output
    for traj in trajectories:
        # Get filtered positions and velocities
        positions = np.array(traj['filtered_positions'])
        velocities = np.array(traj['velocities'])
        features = np.hstack((positions, velocities))
        for i in range(len(features) - input_length - pred_length + 1):
            X.append(features[i:i + input_length])
            y.append(positions[i + input_length:i + input_length + pred_length])
    return np.array(X), np.array(y)


# Normalize trajectories
normalized_trajectories, norm_params = normalize_trajectories(all_trajectories)

# Set sequence parameters
input_length = 10  # Use 10 past points
pred_length = 7    # <- changed to predict 7 future points

# Create sequences
X, y = create_sequences(normalized_trajectories, input_length, pred_length)
print(f"Created {len(X)} training sequences")
print(f"Input shape: {X.shape}, Output shape: {y.shape}")

# Split into train, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

print(f"Training set: {len(X_train)} sequences")
print(f"Validation set: {len(X_val)} sequences")
print(f"Test set: {len(X_test)} sequences")

# Save the processed data
with open('trajectory_data_processed_v2.pkl', 'wb') as f:  # <- renamed file
    pickle.dump({
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test,
        'norm_params': norm_params,
        'input_length': input_length,
        'pred_length': pred_length
    }, f)

print("Sequence creation complete.")
print("Processed data saved to trajectory_data_processed_v2.pkl")
