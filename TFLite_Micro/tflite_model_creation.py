# # tflite_model_creation.py

# import os
# import glob
# import numpy as np
# import pandas as pd
# import tensorflow as tf
# from tensorflow.keras import layers, models


# def load_sutd_dataset(train_dir, test_dir, sampling_rate=100):
#     original_sampling_rate = 100  # Hz

#     def load_split(split_dir):
#         x_list, y_list = [], []
#         files = sorted(glob.glob(os.path.join(split_dir, "*.csv")))
#         for file in files:
#             df = pd.read_csv(file)
#             # downsample
#             df = df.iloc[::(original_sampling_rate // sampling_rate)].reset_index(drop=True)

#             input_features_cols = ['left', 'right']
#             x = df[input_features_cols].values.astype(np.float32)   # shape: (N, 2)
#             y = df['label'].value_counts().idxmax()  # majority label
#             y = np.int32(y)

#             x_list.append(x)
#             y_list.append(y)

#         # pad sequences so they are equal length
#         x_padded = tf.keras.preprocessing.sequence.pad_sequences(
#             x_list, padding="post", dtype="float32"
#         )
#         return np.array(x_padded, dtype=np.float32), np.array(y_list, dtype=np.int32)

#     train_x, train_y = load_split(train_dir)
#     test_x, test_y = load_split(test_dir)

#     return (train_x, train_y), (test_x, test_y)


# def build_and_train_model(x_train, y_train, x_test, y_test, dropout_prob=0.5, epochs=10):
#     n_features = x_train.shape[-1]   # 2 (left, right)
#     n_classes = len(np.unique(y_train))
#     time_steps = x_train.shape[-2]

#     model = models.Sequential([
#         layers.Conv1D(filters=64, kernel_size=3, activation='relu',
#                       input_shape=(time_steps, n_features)),
#         layers.Dropout(dropout_prob),
#         layers.MaxPooling1D(pool_size=10),

#         layers.Flatten(),
#         layers.Dense(100, activation='relu'),
#         layers.Dense(n_classes)  # logits (softmax applied in loss)
#     ])

#     model.compile(optimizer="adam",
#                   loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
#                   metrics=["accuracy"])

#     model.fit(x_train, y_train, epochs=epochs, validation_data=(x_test, y_test))
#     return model


# def convert_to_tflite(model, save_path="model_fp32.tflite"):
#     converter = tf.lite.TFLiteConverter.from_keras_model(model)
#     tflite_model = converter.convert()
#     with open(save_path, "wb") as f:
#         f.write(tflite_model)
#     print(f"✅ Saved FP32 TFLite model at {save_path}")


# def representative_data_gen(x_train):
#     for i in range(min(100, len(x_train))):
#         yield [x_train[i:i+1]]


# def convert_to_int8(model, x_train, save_path="model_int8.tflite"):
#     converter = tf.lite.TFLiteConverter.from_keras_model(model)
#     converter.optimizations = [tf.lite.Optimize.DEFAULT]
#     converter.representative_dataset = lambda: representative_data_gen(x_train)
#     converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
#     converter.inference_input_type = tf.int8
#     converter.inference_output_type = tf.int8

#     tflite_quant_model = converter.convert()
#     with open(save_path, "wb") as f:
#         f.write(tflite_quant_model)
#     print(f"✅ Saved INT8 quantized TFLite model at {save_path}")


# if __name__ == "__main__":
#     train_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/train"  
#     test_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/test"    

#     (x_train, y_train), (x_test, y_test) = load_sutd_dataset(train_dir, test_dir)

#     print(f"Loaded dataset: train={x_train.shape}, test={x_test.shape}, classes={len(np.unique(y_train))}")

#     model = build_and_train_model(x_train, y_train, x_test, y_test, dropout_prob=0.5, epochs=10)

#     # Save FP32 model
#     convert_to_tflite(model, "sutd_model_fp32.tflite")

#     # Save INT8 quantized model
#     convert_to_int8(model, x_train, "sutd_model_int8.tflite")




# tflite_model_creation.py
import os
import glob
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models

# --------------------------
# Dataset Loader
# --------------------------
def load_sutd_dataset(train_dir, test_dir, sampling_rate=100):
    original_sampling_rate = 100  # Hz

    def load_split(split_dir):
        x_list, y_list = [], []
        files = sorted(glob.glob(os.path.join(split_dir, "*.csv")))
        for file in files:
            df = pd.read_csv(file)

            # downsample
            df = df.iloc[::(original_sampling_rate // sampling_rate)].reset_index(drop=True)

            input_features_cols = ['left', 'right']
            x = df[input_features_cols].values.astype(np.float32)   # shape: (N,2)
            y = df['label'].value_counts().idxmax()  # majority label
            y = np.int32(y)

            x_list.append(x)
            y_list.append(y)

        # pad sequences so they are equal length
        x_padded = tf.keras.preprocessing.sequence.pad_sequences(
            x_list, padding="post", dtype="float32"
        )

        # expand dims -> (N, 128, 2, 1)
        x_padded = np.expand_dims(x_padded, axis=-1)
        return np.array(x_padded, dtype=np.float32), np.array(y_list, dtype=np.int32)

    train_x, train_y = load_split(train_dir)
    test_x, test_y = load_split(test_dir)

    return (train_x, train_y), (test_x, test_y)

# --------------------------
# Model Definition
# --------------------------
def build_and_train_model(x_train, y_train, x_test, y_test, dropout_prob=0.5, epochs=10):
    time_steps = x_train.shape[1]   # 128
    n_features = x_train.shape[2]   # 2
    n_classes = len(np.unique(y_train))

    model = models.Sequential([
        layers.Conv2D(32, (3,1), activation='relu', input_shape=(time_steps, n_features, 1)),
        layers.MaxPooling2D((2,1)),
        layers.Dropout(dropout_prob),

        # layers.Flatten(),
        layers.Reshape((-1,)),
        layers.Dense(64, activation='relu'),
        layers.Dense(n_classes)   # logits
    ])

    model.compile(optimizer="adam",
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])

    model.fit(x_train, y_train, epochs=epochs, validation_data=(x_test, y_test))
    return model

# --------------------------
# Conversion Functions
# --------------------------
def convert_to_tflite(model, save_path="model_fp32.tflite"):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open(save_path, "wb") as f:
        f.write(tflite_model)
    print(f"✅ Saved FP32 TFLite model at {save_path}")

def representative_data_gen(x_train):
    for i in range(min(100, len(x_train))):
        sample = x_train[i:i+1]
        yield [sample.astype(np.float32)]

def convert_to_int8(model, x_train, save_path="model_int8.tflite"):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_data_gen(x_train)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_quant_model = converter.convert()
    with open(save_path, "wb") as f:
        f.write(tflite_quant_model)
    print(f"✅ Saved INT8 quantized TFLite model at {save_path}")

# --------------------------
# Evaluation with TFLite
# --------------------------
def evaluate_tflite(tflite_model_path, x_test, y_test, int8=False):
    interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    correct = 0
    for i in range(len(x_test)):
        sample = x_test[i:i+1]

        if int8:
            scale, zero_point = input_details[0]['quantization']
            sample = sample / scale + zero_point
            sample = np.clip(sample, -128, 127).astype(np.int8)

        interpreter.set_tensor(input_details[0]['index'], sample)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])
        pred = np.argmax(output)
        if pred == y_test[i]:
            correct += 1

    acc = correct / len(y_test)
    return acc

# --------------------------
# Utils
# --------------------------
def print_model_size(filepath, name):
    size_bytes = os.path.getsize(filepath)
    size_kb = size_bytes / 1024
    print(f"{name} size: {size_bytes} bytes ({size_kb:.2f} KB)")

# --------------------------
# Main
# --------------------------
if __name__ == "__main__":
    train_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/train"  
    test_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/test"    

    (x_train, y_train), (x_test, y_test) = load_sutd_dataset(train_dir, test_dir)

    print(f"Loaded dataset: train={x_train.shape}, test={x_test.shape}, classes={len(np.unique(y_train))}")

    model = build_and_train_model(x_train, y_train, x_test, y_test, dropout_prob=0.5, epochs=30)

    # Save FP32 model
    fp32_path = "sutd_model_fp32.tflite"
    convert_to_tflite(model, fp32_path)

    # Save INT8 quantized model
    int8_path = "sutd_model_int8.tflite"
    convert_to_int8(model, x_train, int8_path)

    # Evaluate both models
    fp32_acc = evaluate_tflite(fp32_path, x_test, y_test, int8=False)
    int8_acc = evaluate_tflite(int8_path, x_test, y_test, int8=True)

    print(f"\n📊 Test Accuracy:")
    print(f"FP32 model: {fp32_acc:.4f}")
    print(f"INT8 model: {int8_acc:.4f}")

    # Print model sizes
    print("\n📦 Model Sizes:")
    print_model_size(fp32_path, "FP32 model")
    print_model_size(int8_path, "INT8 model")
