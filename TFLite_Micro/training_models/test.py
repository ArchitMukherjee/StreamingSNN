# """
# test_cnn_128x2.py
# Evaluate trained CNN models (Keras and INT8 TFLite)
# on the entire test dataset for binary classification.
# """

# import os
# import glob
# import numpy as np
# import pandas as pd
# import tensorflow as tf

# # -----------------------------------------------------------
# # 1. Configuration
# # -----------------------------------------------------------
# test_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/test"
# keras_model_path = "export/cnn128x2.h5"
# tflite_model_path = "export/cnn128x2_int8.tflite"
# target_len = 128

# # -----------------------------------------------------------
# # 2. Dataset Loader
# # -----------------------------------------------------------
# # def load_test_dataset(test_dir, target_len=128):
# #     """
# #     Loads all CSVs from test_dir with columns ['left', 'right', 'label'].
# #     Pads/truncates to target_len and returns (X, y) arrays.
# #     """
# #     files = sorted(glob.glob(os.path.join(test_dir, "*.csv")))
# #     if not files:
# #         raise FileNotFoundError(f"No CSV files found in {test_dir}")

# #     x_list, y_list = [], []
# #     for file in files:
# #         df = pd.read_csv(file)
# #         if not all(col in df.columns for col in ['left', 'right', 'label']):
# #             raise ValueError(f"Missing columns in {file}")

# #         x = df[['left', 'right']].values.astype(np.float32)
# #         y = df['label'].value_counts().idxmax()  # majority label per file

# #         if len(x) < target_len:
# #             pad_len = target_len - len(x)
# #             x = np.pad(x, ((0, pad_len), (0, 0)), mode='constant')
# #         else:
# #             x = x[:target_len]

# #         x_list.append(x)
# #         y_list.append(np.int32(y))

# #     x_array = np.expand_dims(np.array(x_list, dtype=np.float32), axis=-1)
# #     y_array = np.array(y_list, dtype=np.int32)

# #     print(f"✅ Loaded {len(files)} files from {test_dir}")
# #     print("Shape:", x_array.shape, y_array.shape)
# #     return x_array, y_array

# def load_test_dataset(test_dir, target_len=128, sampling_rate=100,):
#     """
#     Loads all CSVs from test_dir with columns ['left', 'right', 'label'].
#     Downsamples to 'sampling_rate', pads/truncates to target_len,
#     and returns (X, y) arrays shaped (N, target_len, 2, 1).
#     """
#     original_sampling_rate = 100  # Hz (dataset base rate)
#     files = sorted(glob.glob(os.path.join(test_dir, "*.csv")))
#     if not files:
#         raise FileNotFoundError(f"No CSV files found in {test_dir}")

#     x_list, y_list = [], []
#     for file in files:
#         df = pd.read_csv(file)
#         if not all(col in df.columns for col in ['left', 'right', 'label']):
#             raise ValueError(f"Missing columns in {file}")

#         # ---------------------------
#         # Downsample
#         # ---------------------------
#         if sampling_rate < original_sampling_rate:
#             step = original_sampling_rate // sampling_rate
#             df = df.iloc[::step].reset_index(drop=True)
#         elif sampling_rate > original_sampling_rate:
#             print(f"⚠️ Warning: sampling_rate {sampling_rate} > original {original_sampling_rate}, skipping upsample.")
#         # else: no change if same rate

#         # ---------------------------
#         # Extract features and label
#         # ---------------------------
#         x = df[['left', 'right']].values.astype(np.float32)
#         y = df['label'].value_counts().idxmax()  # majority label per file

#         # ---------------------------
#         # Pad / truncate
#         # ---------------------------
#         if len(x) < target_len:
#             pad_len = target_len - len(x)
#             x = np.pad(x, ((0, pad_len), (0, 0)), mode='constant')
#         else:
#             x = x[:target_len]

#         x_list.append(x)
#         y_list.append(np.int32(y))

#     # Final arrays
#     x_array = np.expand_dims(np.array(x_list, dtype=np.float32), axis=-1)
#     y_array = np.array(y_list, dtype=np.int32)

#     print(f"✅ Loaded {len(files)} files from {test_dir}")
#     print(f"Sampling rate: {sampling_rate} Hz  |  Shape: {x_array.shape}, {y_array.shape}")
#     return x_array, y_array


# test_x, test_y = load_test_dataset(test_dir, target_len, sampling_rate=100)

# # -----------------------------------------------------------
# # 3. Keras Model Evaluation
# # -----------------------------------------------------------
# if os.path.exists(keras_model_path):
#     model = tf.keras.models.load_model(keras_model_path)
#     keras_probs = model.predict(test_x).squeeze()
#     keras_preds = (keras_probs > 0.5).astype(int)

#     keras_acc = np.mean(keras_preds == test_y)
#     print("\n=== KERAS MODEL RESULTS ===")
#     print("Accuracy:", keras_acc)
#     print("Sample predictions:", keras_preds[:10])
# else:
#     print("❌ Keras model not found at", keras_model_path)
#     keras_probs, keras_preds, keras_acc = None, None, None

# # -----------------------------------------------------------
# # 4. TFLite INT8 Model Evaluation
# # -----------------------------------------------------------
# if os.path.exists(tflite_model_path):
#     interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
#     interpreter.allocate_tensors()

#     input_details = interpreter.get_input_details()
#     output_details = interpreter.get_output_details()
#     input_scale, input_zp = input_details[0]['quantization']
#     output_scale, output_zp = output_details[0]['quantization']

#     tflite_probs, tflite_preds = [], []
#     for i in range(len(test_x)):
#         x_sample = test_x[i:i+1]
#         x_int8 = np.round(x_sample / input_scale + input_zp).astype(np.int8)

#         interpreter.set_tensor(input_details[0]['index'], x_int8)
#         interpreter.invoke()
#         output_data = interpreter.get_tensor(output_details[0]['index'])

#         # Dequantize
#         prob = (output_data.astype(np.float32) - output_zp) * output_scale
#         pred = int(prob > 0.5)
#         tflite_probs.append(float(prob))
#         tflite_preds.append(pred)

#     tflite_probs = np.array(tflite_probs)
#     tflite_preds = np.array(tflite_preds)
#     tflite_acc = np.mean(tflite_preds == test_y)

#     print("\n=== TFLITE INT8 MODEL RESULTS ===")
#     print("Accuracy:", tflite_acc)
#     print("Sample predictions:", tflite_preds[:10])
# else:
#     print("❌ TFLite model not found at", tflite_model_path)
#     tflite_probs, tflite_preds, tflite_acc = None, None, None

# # -----------------------------------------------------------
# # 5. Comparison Summary
# # -----------------------------------------------------------
# if keras_acc is not None and tflite_acc is not None:
#     print("\n=== COMPARISON SUMMARY ===")
#     print(f"Keras Accuracy:  {keras_acc:.4f}")
#     print(f"TFLite Accuracy: {tflite_acc:.4f}")
#     diff = np.mean(np.abs(keras_probs - tflite_probs))
#     print(f"Mean probability difference: {diff:.6f}")



"""
test_cnn_128x2.py
Evaluate trained CNN models (Keras and INT8 TFLite)
on the entire test dataset for binary classification.
Also prints parameter count and average inference time.
"""

import os
import glob
import numpy as np
import pandas as pd
import tensorflow as tf
import time

# -----------------------------------------------------------
# 1. Configuration
# -----------------------------------------------------------
test_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/test"
keras_model_path = "export/cnn128x2.h5"
tflite_model_path = "export/cnn128x2_int8.tflite"
target_len = 128

# -----------------------------------------------------------
# 2. Dataset Loader
# -----------------------------------------------------------
def load_test_dataset(test_dir, target_len=128, sampling_rate=100):
    """
    Loads all CSVs from test_dir with columns ['left', 'right', 'label'].
    Downsamples to 'sampling_rate', pads/truncates to target_len,
    and returns (X, y) arrays shaped (N, target_len, 2, 1).
    """
    original_sampling_rate = 100  # Hz (dataset base rate)
    files = sorted(glob.glob(os.path.join(test_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {test_dir}")

    x_list, y_list = [], []
    for file in files:
        df = pd.read_csv(file)
        if not all(col in df.columns for col in ['left', 'right', 'label']):
            raise ValueError(f"Missing columns in {file}")

        # Downsample
        if sampling_rate < original_sampling_rate:
            step = original_sampling_rate // sampling_rate
            df = df.iloc[::step].reset_index(drop=True)
        elif sampling_rate > original_sampling_rate:
            print(f"⚠️ Warning: sampling_rate {sampling_rate} > original {original_sampling_rate}, skipping upsample.")

        # Extract features and label
        x = df[['left', 'right']].values.astype(np.float32)
        y = df['label'].value_counts().idxmax()  # majority label per file

        # Pad / truncate
        if len(x) < target_len:
            pad_len = target_len - len(x)
            x = np.pad(x, ((0, pad_len), (0, 0)), mode='constant')
        else:
            x = x[:target_len]

        x_list.append(x)
        y_list.append(np.int32(y))

    # Final arrays
    x_array = np.expand_dims(np.array(x_list, dtype=np.float32), axis=-1)
    y_array = np.array(y_list, dtype=np.int32)

    print(f"✅ Loaded {len(files)} files from {test_dir}")
    print(f"Sampling rate: {sampling_rate} Hz  |  Shape: {x_array.shape}, {y_array.shape}")
    return x_array, y_array


test_x, test_y = load_test_dataset(test_dir, target_len, sampling_rate=100)

# -----------------------------------------------------------
# 3. Keras Model Evaluation
# -----------------------------------------------------------
if os.path.exists(keras_model_path):
    model = tf.keras.models.load_model(keras_model_path)

    # Parameter count
    total_params = model.count_params()

    # Measure inference time
    start_time = time.perf_counter()
    keras_probs = model.predict(test_x).squeeze()
    end_time = time.perf_counter()

    keras_infer_time = (end_time - start_time) / len(test_x) * 1000  # ms per sample

    keras_preds = (keras_probs > 0.5).astype(int)
    keras_acc = np.mean(keras_preds == test_y)

    print("\n=== KERAS MODEL RESULTS ===")
    print(f"Accuracy: {keras_acc:.4f}")
    print(f"Total parameters: {total_params:,}")
    print(f"Average inference time: {keras_infer_time:.4f} ms/sample")
    print("Sample predictions:", keras_preds[:10])
else:
    print("❌ Keras model not found at", keras_model_path)
    keras_probs, keras_preds, keras_acc, total_params, keras_infer_time = None, None, None, None, None

# -----------------------------------------------------------
# 4. TFLite INT8 Model Evaluation
# -----------------------------------------------------------
if os.path.exists(tflite_model_path):
    interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_scale, input_zp = input_details[0]['quantization']
    output_scale, output_zp = output_details[0]['quantization']

    tflite_probs, tflite_preds = [], []
    durations = []

    for i in range(len(test_x)):
        x_sample = test_x[i:i+1]
        x_int8 = np.round(x_sample / input_scale + input_zp).astype(np.int8)
        interpreter.set_tensor(input_details[0]['index'], x_int8)

        start_time = time.perf_counter()
        interpreter.invoke()
        end_time = time.perf_counter()
        durations.append(end_time - start_time)

        output_data = interpreter.get_tensor(output_details[0]['index'])
        prob = (output_data.astype(np.float32) - output_zp) * output_scale
        pred = int(prob > 0.5)
        tflite_probs.append(float(prob))
        tflite_preds.append(pred)

    tflite_probs = np.array(tflite_probs)
    tflite_preds = np.array(tflite_preds)
    tflite_acc = np.mean(tflite_preds == test_y)
    avg_tflite_time = np.mean(durations) * 1000  # ms/sample

    print("\n=== TFLITE INT8 MODEL RESULTS ===")
    print(f"Accuracy: {tflite_acc:.4f}")
    print(f"Average inference time: {avg_tflite_time:.4f} ms/sample")
    print("Sample predictions:", tflite_preds[:10])
else:
    print("❌ TFLite model not found at", tflite_model_path)
    tflite_probs, tflite_preds, tflite_acc, avg_tflite_time = None, None, None, None

# -----------------------------------------------------------
# 5. Comparison Summary
# -----------------------------------------------------------
if keras_acc is not None and tflite_acc is not None:
    print("\n=== COMPARISON SUMMARY ===")
    print(f"Keras Accuracy:       {keras_acc:.4f}")
    print(f"TFLite Accuracy:      {tflite_acc:.4f}")
    print(f"Keras Parameters:     {total_params:,}")
    print(f"Keras Avg Time:       {keras_infer_time:.4f} ms/sample")
    print(f"TFLite Avg Time:      {avg_tflite_time:.4f} ms/sample")
    diff = np.mean(np.abs(keras_probs - tflite_probs))
    print(f"Mean probability diff: {diff:.6f}")
