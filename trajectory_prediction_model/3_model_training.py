import pickle
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Reshape, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import os

# Set TensorFlow to only use GPU memory as needed (prevents OOM errors)
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    print("GPU is available. Using GPU for training.")
    tf.config.experimental.set_memory_growth(physical_devices[0], True)
else:
    print("No GPU found. Using CPU for training (this may be slow).")

print("Starting model training...")

# Load the processed data
try:
    with open('trajectory_data_processed.pkl', 'rb') as f:
        data = pickle.load(f)

    X_train = data['X_train']
    y_train = data['y_train']
    X_val = data['X_val']
    y_val = data['y_val']
    norm_params = data['norm_params']
    input_length = data['input_length']
    pred_length = data['pred_length']

    print(f"Loaded training data with {len(X_train)} training sequences")
    print(f"Input shape: {X_train.shape}, Output shape: {y_train.shape}")

except FileNotFoundError:
    print("Error: trajectory_data_processed.pkl not found. Run 2_sequence_creation.py first.")
    exit(1)

# Create model output directory
models_dir = "models"
os.makedirs(models_dir, exist_ok=True)


# Define the model
def create_model():
    input_shape = (input_length, X_train.shape[2])
    output_size = pred_length * 3
    model = Sequential([
        Input(shape=input_shape),
        LSTM(128, return_sequences=True),
        Dropout(0.2),
        LSTM(64),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dense(output_size),
        Reshape((pred_length, 3))
    ])

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    model.summary()
    return model


# Create the model
model = create_model()

# Set up callbacks
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=0.0001,
        verbose=1
    ),
    ModelCheckpoint(
        filepath=os.path.join(models_dir, 'best_model.h5'),
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
]

# Train the model
print("Training the model...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=200,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# Save the final model
model.save(os.path.join(models_dir, 'final_model.h5'))
print(f"Model saved to {os.path.join(models_dir, 'final_model.h5')}")

# Save the training history
with open(os.path.join(models_dir, 'training_history.pkl'), 'wb') as f:
    pickle.dump(history.history, f)

# Plot training history
plt.figure(figsize=(12, 4))

# Loss plot
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# Learning rate plot
if 'lr' in history.history:
    plt.subplot(1, 2, 2)
    plt.plot(history.history['lr'])
    plt.title('Learning Rate')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')

plt.tight_layout()
plt.savefig(os.path.join(models_dir, 'training_history.png'))
plt.close()

print("Model training complete.")
print(f"Training history saved to {os.path.join(models_dir, 'training_history.png')}")
