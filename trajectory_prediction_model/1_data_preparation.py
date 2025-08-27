import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

print("Starting data preparation...")

# Load all trajectory files
dataset_dir = "../ball_trajectories"  # Assuming the dataset is one level up
all_trajectories = []

# Check if directory exists
if not os.path.exists(dataset_dir):
    raise FileNotFoundError(f"Dataset directory {dataset_dir} not found")

# Load trajectories
for file in os.listdir(dataset_dir):
    if file.startswith("trajectory_") and file.endswith(".pkl"):
        file_path = os.path.join(dataset_dir, file)
        try:
            with open(file_path, 'rb') as f:
                trajectory = pickle.load(f)

                # Only include trajectories with sufficient points (e.g., at least 15)
                if len(trajectory['timestamps']) >= 15:
                    all_trajectories.append(trajectory)
                else:
                    print(f"Skipping {file}: Too few points ({len(trajectory['timestamps'])})")
        except Exception as e:
            print(f"Error loading {file}: {e}")

print(f"Loaded {len(all_trajectories)} valid trajectories")

# Visualize trajectory lengths
trajectory_lengths = [len(traj['timestamps']) for traj in all_trajectories]
plt.figure(figsize=(10, 6))
plt.hist(trajectory_lengths, bins=20)
plt.title('Distribution of Trajectory Lengths')
plt.xlabel('Number of Points')
plt.ylabel('Count')
plt.savefig('trajectory_length_distribution.png')
plt.close()

# Analyze and visualize some sample trajectories
print("Analyzing sample trajectories...")


def plot_sample_trajectory(trajectory, index):
    positions = np.array(trajectory['filtered_positions'])

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Plot the trajectory
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=2)

    # Mark start and end
    ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2], c='green', marker='o', s=100, label='Start')
    ax.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2], c='red', marker='x', s=100, label='End')

    # Add labels and title
    ax.set_xlabel('X (meters)')
    ax.set_ylabel('Y (meters)')
    ax.set_zlabel('Z (meters)')
    ax.set_title(f'Sample Trajectory {index + 1} - {len(positions)} points')
    ax.legend()

    # Save the figure
    plt.savefig(f'sample_trajectory_{index + 1}.png')
    plt.close()


# Plot a few sample trajectories
for i in range(min(5, len(all_trajectories))):
    plot_sample_trajectory(all_trajectories[i], i)

# Save the raw trajectories for the next step
with open('raw_trajectories.pkl', 'wb') as f:
    pickle.dump(all_trajectories, f)

print("Data preparation complete.")
print(f"Saved {len(all_trajectories)} trajectories to raw_trajectories.pkl")