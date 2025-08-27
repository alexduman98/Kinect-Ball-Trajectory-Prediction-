import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import load_model
import tensorflow as tf

# Create evaluation folder
eval_dir = "evaluation_v2"
os.makedirs(eval_dir, exist_ok=True)

# Load the model without compiling
model = load_model('final_model_v2_better.h5', compile=False)

# Recompile it properly (fixes the 'mse' issue)
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.MeanSquaredError(),
    metrics=[tf.keras.metrics.MeanAbsoluteError()]
)

print("Model loaded and recompiled.")

# Load dataset
with open('trajectory_data_processed_v2.pkl', 'rb') as f:
    data = pickle.load(f)

X_test = data['X_test']
y_test = data['y_test']
pred_length = data['pred_length']  # Should be 7

# Flatten target for comparison
y_test_flat = y_test.reshape((y_test.shape[0], pred_length * 3))

# Predict
y_pred_flat = model.predict(X_test)
y_pred = y_pred_flat.reshape((y_test.shape[0], pred_length, 3))

# Compute evaluation metrics
mse = mean_squared_error(y_test_flat, y_pred_flat)
mae = mean_absolute_error(y_test_flat, y_pred_flat)
rmse = np.sqrt(mse)

# Print metrics
print(f"\nEvaluation Results:")
print(f"  MSE  : {mse:.6f}")
print(f"  RMSE : {rmse:.6f}")
print(f"  MAE  : {mae:.6f}")

# Save metrics to a text file
with open(os.path.join(eval_dir, "metrics.txt"), "w") as f:
    f.write(f"Evaluation Results:\n")
    f.write(f"  MSE  : {mse:.6f}\n")
    f.write(f"  RMSE : {rmse:.6f}\n")
    f.write(f"  MAE  : {mae:.6f}\n")

# Plot predictions vs ground truth for 15 samples
for i in range(min(15, len(y_test))):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    true_points = y_test[i]
    pred_points = y_pred[i]

    ax.plot(true_points[:, 0], true_points[:, 1], true_points[:, 2], 'g-', label='Ground Truth')
    ax.plot(pred_points[:, 0], pred_points[:, 1], pred_points[:, 2], 'r--', label='Prediction')

    ax.set_title(f'Sample {i+1} Prediction vs Ground Truth')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()

    plt.savefig(os.path.join(eval_dir, f'sample_{i+1}_comparison.png'))
    plt.close()

print(f"Evaluation results and 15 plots saved to: {eval_dir}/")
