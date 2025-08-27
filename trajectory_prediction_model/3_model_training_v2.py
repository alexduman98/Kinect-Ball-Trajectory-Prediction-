import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, LayerNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

print("Starting enhanced model training...")

# Load the v2 dataset
with open('trajectory_data_processed_v2.pkl', 'rb') as f:
    data = pickle.load(f)

X_train = data['X_train']
y_train = data['y_train']
X_val = data['X_val']
y_val = data['y_val']
X_test = data['X_test']
y_test = data['y_test']
input_length = data['input_length']
pred_length = data['pred_length']

y_train = y_train.reshape((y_train.shape[0], pred_length * 3))
y_val = y_val.reshape((y_val.shape[0], pred_length * 3))
y_test = y_test.reshape((y_test.shape[0], pred_length * 3))


model = Sequential([
    Bidirectional(LSTM(128, return_sequences=True), input_shape=(input_length, 6)),
    LayerNormalization(),
    Dropout(0.3),

    Bidirectional(LSTM(128, return_sequences=True)),
    LayerNormalization(),
    Dropout(0.3),

    Bidirectional(LSTM(64)),
    LayerNormalization(),
    Dropout(0.3),

    Dense(256, activation='relu'),
    Dropout(0.2),

    Dense(pred_length * 3)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# In case there are no improvements stop
early_stop = EarlyStopping(monitor='val_loss', patience=40, restore_best_weights=True)
checkpoint = ModelCheckpoint('best_model_v2_better.h5', monitor='val_loss', save_best_only=True)


history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=1000,
    batch_size=32,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

# Final evaluation
test_loss, test_mae = model.evaluate(X_test, y_test)
print(f"\nFinal Test Loss (MSE): {test_loss:.6f}, Test MAE: {test_mae:.6f}")

# Save the final model
model.save('final_model_v2_better.h5')
print("Training complete. Saved final_model_v2_better.h5")
