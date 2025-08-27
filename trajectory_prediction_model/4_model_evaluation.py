import pickle
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from mpl_toolkits.mplot3d import Axes3D
import os

print("Starting model evaluation...")

# Show current working directory for debugging
print("Current working directory:", os.getcwd())

# Create output directory for visualisations
viz_dir = "visualizations"
os.makedirs(viz_dir, exist_ok=True)

# Load the model (.h5 fallback with compile=False to fix 'mse' error)
models_dir = "models"
model = None

best_model_path = os.path.join(models_dir, 'best_model.h5')
final_model_path = os.path.join(models_dir, 'final_model.h5')

if os.path.exists(best_model_path):
    model = tf.keras.models.load_model(best_model_path, compile=False)
    print("✅ Loaded best_model.h5")
elif os.path.exists(final_model_path):
    model = tf.keras.models.load_model(final_model_path, compile=False)
    print("✅ Loaded final_model.h5")
else:
    print("❌ Error: No model file found in 'models' directory.")
    exit(1)

# Recompile the model after loading
model.compile(optimizer='adam', loss=tf.keras.losses.MeanSquaredError())

# Load the processed data
try:
    with open('trajectory_data_processed.pkl', 'rb') as f:
        data = pickle.load(f)

    X_test = data['X_test']
    y_test = data['y_test']
    norm_params = data['norm_params']
    input_length = data['input_length']
    pred_length = data['pred_length']

    print(f"✅ Loaded test data: {len(X_test)} sequences")
except FileNotFoundError:
    print("❌ Error: trajectory_data_processed.pkl not found.")
    exit(1)

# Evaluate the model
print("📊 Evaluating model on test set...")
test_loss = model.evaluate(X_test, y_test, verbose=1)
print(f"Test Loss: {test_loss:.6f}")

# Make predictions
print("🤖 Generating predictions...")
predictions = model.predict(X_test)
predictions = predictions.reshape(-1, pred_length, 3)

# Denormalise predictions
pos_min = norm_params['pos_min']
pos_range = norm_params['pos_range']

y_test_denorm = y_test * pos_range + pos_min
pred_denorm = predictions * pos_range + pos_min

# Compute RMSE per prediction step
mse_per_step = np.mean((y_test_denorm - pred_denorm) ** 2, axis=(0, 2))
rmse_per_step = np.sqrt(mse_per_step)

# Plot RMSE over time
plt.figure(figsize=(10, 6))
plt.plot(range(1, pred_length + 1), rmse_per_step, '-o')
plt.title('Prediction RMSE by Time Step')
plt.xlabel('Steps into the Future')
plt.ylabel('RMSE (meters)')
plt.grid(True)
plt.savefig(os.path.join(viz_dir, 'prediction_error_by_step.png'))
plt.close()


# 🔍 Function to plot sample trajectories
def plot_trajectory(actual, predicted, input_sequence, idx):
    input_seq_denorm = input_sequence[:, :3] * pos_range + pos_min

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(input_seq_denorm[:, 0], input_seq_denorm[:, 1], input_seq_denorm[:, 2],
            'b-', linewidth=2, label='Historical Path')

    ax.plot(actual[:, 0], actual[:, 1], actual[:, 2],
            'g-', linewidth=2, label='Actual Future')

    ax.plot(predicted[:, 0], predicted[:, 1], predicted[:, 2],
            'r--', linewidth=2, label='Predicted Future')

    ax.scatter(input_seq_denorm[-1, 0], input_seq_denorm[-1, 1], input_seq_denorm[-1, 2],
               c='blue', marker='o', s=100, label='Last Input Point')
    ax.scatter(actual[0, 0], actual[0, 1], actual[0, 2],
               c='green', marker='o', s=100, label='First Actual')
    ax.scatter(predicted[0, 0], predicted[0, 1], predicted[0, 2],
               c='red', marker='o', s=100, label='First Predicted')

    ax.set_xlabel('X (meters)')
    ax.set_ylabel('Y (meters)')
    ax.set_zlabel('Z (meters)')
    ax.set_title(f'Trajectory Prediction Example {idx + 1}')
    ax.legend()

    plt.savefig(os.path.join(viz_dir, f'trajectory_prediction_{idx + 1}.png'))
    plt.close()


# Visualise a few predictions
print("🎯 Visualising sample predictions...")
num_examples = 10
random_indices = np.random.choice(len(X_test), num_examples, replace=False)

for i, idx in enumerate(random_indices):
    plot_trajectory(
        y_test_denorm[idx],
        pred_denorm[idx],
        X_test[idx],
        i
    )

# Compute overall RMSE
overall_rmse = np.sqrt(np.mean((y_test_denorm - pred_denorm) ** 2))
print(f"📏 Overall RMSE: {overall_rmse:.4f} meters")

# Save metrics
with open(os.path.join(viz_dir, 'evaluation_metrics.txt'), 'w') as f:
    f.write(f"Test Loss: {test_loss:.6f}\n")
    f.write(f"Overall RMSE: {overall_rmse:.4f} meters\n\n")
    f.write("RMSE by prediction step:\n")
    for step, rmse in enumerate(rmse_per_step):
        f.write(f"Step {step + 1}: {rmse:.4f} meters\n")

print("✅ Evaluation complete. Results saved to:", viz_dir)
