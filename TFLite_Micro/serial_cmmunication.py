# import os
# import time
# import serial
# import re
# import numpy as np
# import pandas as pd
# import tensorflow as tf
# import glob

# # ------------------------
# # Dataset Loader Functions
# # ------------------------

# def convert_list_to_simple_string(data):
#     """Convert list of lists (Nx2) into space-separated string of 256 floats."""
#     result = []
#     for sublist in data:
#         result.extend(sublist)
#     return ' '.join(map(str, result))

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
#             x = df[input_features_cols].values.astype(np.float32)
#             y = df['label'].value_counts().idxmax()  # majority label
#             y = np.int32(y)
#             x_list.append(x)
#             y_list.append(y)

#         # pad sequences
#         x_padded = tf.keras.preprocessing.sequence.pad_sequences(
#             x_list, maxlen=128, padding="post", dtype="float32"
#         )
#         return np.array(x_padded, dtype=np.float32), np.array(y_list, dtype=np.int32)

#     train_x, train_y = load_split(train_dir)
#     test_x, test_y = load_split(test_dir)
#     return (train_x, train_y), (test_x, test_y)


# # ------------------------
# # ESP32 Serial Inference
# # ------------------------

# def run_esp32_inference(port, baudrate, test_x, test_y, log_path="inference_log.csv"):
#     # Open serial connection
#     ser = serial.Serial(port, baudrate, timeout=5)
#     time.sleep(2)  # Wait for ESP32 reset
#     print("✅ Connected to ESP32 on", port)

#     results = []

#     for i in range(len(test_x)):
#         sample = test_x[i]
#         label = int(test_y[i])

#         # Prepare input string (256 floats = 128x2)
#         input_str = convert_list_to_simple_string(sample)

#         # Send the data
#         ser.reset_input_buffer()
#         ser.write((input_str + "\n").encode())
#         print(f"📤 Sent sample {i+1}/{len(test_x)} (Label={label})")

#         # Wait and read response
#         response_lines = []
#         start_time = time.time()
#         while True:
#             line = ser.readline().decode(errors="ignore").strip()
#             if line:
#                 response_lines.append(line)
#                 # Look for inference result marker
#                 if "--- Inference Result ---" in line:
#                     # Read next few lines
#                     for _ in range(4):
#                         next_line = ser.readline().decode(errors="ignore").strip()
#                         if next_line:
#                             response_lines.append(next_line)
#                     break
#             if time.time() - start_time > 10:
#                 print("⚠️ Timeout waiting for response.")
#                 break

#         # Parse predicted class and inference time
#         joined = "\n".join(response_lines)
#         pred_match = re.search(r"Predicted class:\s*(\d+)", joined)
#         time_match = re.search(r"Inference time:\s*(\d+)\s*us", joined)

#         predicted = int(pred_match.group(1)) if pred_match else -1
#         inference_time = int(time_match.group(1)) if time_match else -1

#         print(f"✅ Label={label}, Predicted={predicted}, Time={inference_time} us")

#         results.append({"Label": label, "Predicted": predicted, "InferenceTime_us": inference_time})

#         # Small delay before next sample
#         time.sleep(1)

#     # Save results
#     df = pd.DataFrame(results)
#     df.to_csv(log_path, index=False)
#     print(f"\n📁 Results saved to {log_path}")


# # ------------------------
# # Main
# # ------------------------

# if __name__ == "__main__":
#     # Modify paths as per your setup
#     train_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/train"
#     test_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/test"

#     (x_train, y_train), (x_test, y_test) = load_sutd_dataset(train_dir, test_dir)

#     esp32_port = "/dev/cu.usbserial-10"
#     baudrate = 115200

#     run_esp32_inference(esp32_port, baudrate, x_test, y_test, log_path="esp32_inference_results.csv")



import os
import time
import serial
import re
import numpy as np
import pandas as pd
import tensorflow as tf
import glob

# ------------------------
# Dataset Loader Functions
# ------------------------

def convert_list_to_simple_string(data):
    """Convert list of lists (Nx2) into space-separated string of 256 floats."""
    result = []
    for sublist in data:
        result.extend(sublist)
    return ' '.join(map(str, result))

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
            x = df[input_features_cols].values.astype(np.float32)
            y = df['label'].value_counts().idxmax()  # majority label
            y = np.int32(y)
            x_list.append(x)
            y_list.append(y)

        # pad sequences
        x_padded = tf.keras.preprocessing.sequence.pad_sequences(
            x_list, maxlen=128, padding="post", dtype="float32"
        )
        return np.array(x_padded, dtype=np.float32), np.array(y_list, dtype=np.int32)

    train_x, train_y = load_split(train_dir)
    test_x, test_y = load_split(test_dir)
    return (train_x, train_y), (test_x, test_y)


# ------------------------
# ESP32 Serial Inference
# ------------------------

def run_esp32_inference(port, baudrate, test_x, test_y, log_path="inference_log.csv"):
    # Open serial connection
    ser = serial.Serial(port, baudrate, timeout=5)
    time.sleep(2)  # Wait for ESP32 reset
    print("✅ Connected to ESP32 on", port)

    results = []
    correct = 0
    total_time = 0
    valid_inferences = 0

    for i in range(len(test_x)):
        sample = test_x[i]
        label = int(test_y[i])

        # Prepare input string (256 floats = 128x2)
        input_str = convert_list_to_simple_string(sample)

        # Send the data
        ser.reset_input_buffer()
        ser.write((input_str + "\n").encode())
        print(f"📤 Sent sample {i+1}/{len(test_x)} (Label={label})")

        # Wait and read response
        response_lines = []
        start_time = time.time()
        while True:
            line = ser.readline().decode(errors="ignore").strip()
            if line:
                response_lines.append(line)
                # Look for inference result marker
                if "--- Inference Result ---" in line:
                    # Read next few lines
                    for _ in range(4):
                        next_line = ser.readline().decode(errors="ignore").strip()
                        if next_line:
                            response_lines.append(next_line)
                    break
            if time.time() - start_time > 10:
                print("⚠️ Timeout waiting for response.")
                break

        # Parse predicted class and inference time
        joined = "\n".join(response_lines)
        pred_match = re.search(r"Predicted class:\s*(\d+)", joined)
        time_match = re.search(r"Inference time:\s*(\d+)\s*us", joined)

        predicted = int(pred_match.group(1)) if pred_match else -1
        inference_time = int(time_match.group(1)) if time_match else -1

        print(f"✅ Label={label}, Predicted={predicted}, Time={inference_time} us")

        results.append({"Label": label, "Predicted": predicted, "InferenceTime_us": inference_time})

        # Update accuracy and timing stats
        if predicted != -1 and inference_time != -1:
            valid_inferences += 1
            total_time += inference_time
            if predicted == label:
                correct += 1

        # Small delay before next sample
        time.sleep(1)

    # Close serial connection
    ser.close()

    # Save results
    df = pd.DataFrame(results)
    df.to_csv(log_path, index=False)

    # Compute metrics
    accuracy = (correct / valid_inferences * 100) if valid_inferences > 0 else 0
    avg_time = (total_time / valid_inferences) if valid_inferences > 0 else 0

    print(f"\n📁 Results saved to {log_path}")
    print("------------------------------------------------------------")
    print(f"✅ Total Samples Tested: {len(test_x)}")
    print(f"🎯 Valid Inferences:     {valid_inferences}")
    print(f"📊 Accuracy:             {accuracy:.2f}%")
    print(f"⚡ Avg Inference Time:   {avg_time:.2f} µs")
    print("------------------------------------------------------------")


# ------------------------
# Main
# ------------------------

if __name__ == "__main__":
    # Modify paths as per your setup
    train_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/train"
    test_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/test"

    (x_train, y_train), (x_test, y_test) = load_sutd_dataset(train_dir, test_dir)

    esp32_port = "/dev/cu.usbserial-10"
    baudrate = 115200

    run_esp32_inference(esp32_port, baudrate, x_test, y_test, log_path="esp32_inference_results.csv")
