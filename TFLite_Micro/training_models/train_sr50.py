"""
train_cnn_128x2.py
Train a simple 2D CNN on 128x2 data for binary classification
and export both Keras and quantized TFLite models for ESP32.
"""

import os
import glob
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models

# -----------------------------------------------------------
# 1. Dataset Loader
# -----------------------------------------------------------
def load_sutd_dataset(train_dir, test_dir, sampling_rate=50, target_len=128):
    """
    Loads all CSV files from train_dir and test_dir.
    Each CSV must have columns: ['left', 'right', 'label'].
    Downsamples to sampling_rate, pads/truncates to target_len,
    and returns arrays shaped (N, target_len, 2, 1).
    """
    original_sampling_rate = 100  # Hz

    def load_split(split_dir):
        x_list, y_list = [], []
        files = sorted(glob.glob(os.path.join(split_dir, "*.csv")))
        if len(files) == 0:
            raise FileNotFoundError(f"No CSV files found in {split_dir}")

        for file in files:
            df = pd.read_csv(file)

            # Downsample
            df = df.iloc[::(original_sampling_rate // sampling_rate)].reset_index(drop=True)

            # Input features and label
            input_cols = ['left', 'right']
            x = df[input_cols].values.astype(np.float32)
            y = df['label'].value_counts().idxmax()  # majority label per file
            y = np.int32(y)

            # Pad or truncate to fixed target length
            if len(x) < target_len:
                pad_len = target_len - len(x)
                x = np.pad(x, ((0, pad_len), (0, 0)), mode='constant')
            else:
                x = x[:target_len]

            x_list.append(x)
            y_list.append(y)

        x_array = np.array(x_list, dtype=np.float32)
        y_array = np.array(y_list, dtype=np.int32)

        # Add channel dimension: (N, 128, 2, 1)
        x_array = np.expand_dims(x_array, axis=-1)
        return x_array, y_array

    train_x, train_y = load_split(train_dir)
    test_x, test_y = load_split(test_dir)

    return (train_x, train_y), (test_x, test_y)


# -----------------------------------------------------------
# 2. Training Configuration
# -----------------------------------------------------------
train_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/train"  
test_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/test"    
output_dir = "export"
os.makedirs(output_dir, exist_ok=True)

(train_x, train_y), (test_x, test_y) = load_sutd_dataset(train_dir, test_dir)
print("Train shape:", train_x.shape, train_y.shape)
print("Test shape:", test_x.shape, test_y.shape)

# -----------------------------------------------------------
# 3. Define CNN Model
# -----------------------------------------------------------
model = models.Sequential([
    layers.Input(shape=(128, 2, 1)),
    layers.Conv2D(8, kernel_size=(3, 2), padding="same", activation="relu"),
    layers.MaxPool2D(pool_size=(2, 1)),
    layers.Dropout(0.2),
    layers.Flatten(),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid"),  # binary output
])

model.compile(optimizer="adam",
              loss="binary_crossentropy",
              metrics=["accuracy"])

model.summary()

# -----------------------------------------------------------
# 4. Train Model
# -----------------------------------------------------------
history = model.fit(
    train_x, train_y,
    validation_data=(test_x, test_y),
    epochs=30,
    batch_size=16,
    verbose=2
)

# Save Keras model
keras_path = os.path.join(output_dir, "cnn128x2_sr50.h5")
model.save(keras_path)
print("✅ Saved Keras model to", keras_path)

# -----------------------------------------------------------
# 5. Convert to int8 TFLite for ESP32
# -----------------------------------------------------------
def rep_data_gen():
    for i in range(min(100, len(train_x))):
        yield [train_x[i:i+1].astype(np.float32)]

tflite_int8_path = os.path.join(output_dir, "cnn128x2_int8_sr50.tflite")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = rep_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_int8_model = converter.convert()
with open(tflite_int8_path, "wb") as f:
    f.write(tflite_int8_model)

print("✅ Saved INT8 TFLite model to", tflite_int8_path)
print("Model size:", os.path.getsize(tflite_int8_path) / 1024, "KB")

# -----------------------------------------------------------
# 6. Optional: quick test inference
# -----------------------------------------------------------
interpreter = tf.lite.Interpreter(model_content=tflite_int8_model)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Input details:", input_details)
print("Output details:", output_details)

# Dummy input
x_test_sample = test_x[0:1]
input_scale, input_zp = input_details[0]['quantization']
x_int8 = np.round(x_test_sample / input_scale + input_zp).astype(np.int8)

interpreter.set_tensor(input_details[0]['index'], x_int8)
interpreter.invoke()
output_data = interpreter.get_tensor(output_details[0]['index'])
print("Quantized output:", output_data)
print("Dequantized:", (output_data - output_details[0]['quantization'][1]) *
      output_details[0]['quantization'][0])
