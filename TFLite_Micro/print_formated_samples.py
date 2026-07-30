import os
import glob
import numpy as np
import pandas as pd
import tensorflow as tf
# from tensorflow.keras import layers, models


def convert_list_to_string(data):
    """
    Convert a list of lists to a semicolon-separated string.
    
    Args:
        data: A list of lists, e.g., [[a,b], [c,d], ...]
    
    Returns:
        A string in format "a,b;c,d;..."
    """
    return ';'.join(','.join(map(str, sublist)) for sublist in data)



def convert_list_to_simple_string(data):
    """
    Convert a list of lists to a space-separated string.
    
    Args:
        data: A list of lists, e.g., [[a,b], [c,d], ...]
    
    Returns:
        A string in format "a b c d ..."
    """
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
            x = df[input_features_cols].values.astype(np.float32)   # shape: (N, 2)
            y = df['label'].value_counts().idxmax()  # majority label
            y = np.int32(y)

            x_list.append(x)
            y_list.append(y)

        # pad sequences so they are equal length
        x_padded = tf.keras.preprocessing.sequence.pad_sequences(
            x_list, padding="post", dtype="float32"
        )
        return np.array(x_padded, dtype=np.float32), np.array(y_list, dtype=np.int32)

    train_x, train_y = load_split(train_dir)
    test_x, test_y = load_split(test_dir)

    return (train_x, train_y), (test_x, test_y)

train_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/train"  
test_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/test"    

(x_train, y_train), (x_test, y_test) = load_sutd_dataset(train_dir, test_dir)

for i in range(len(x_test)):
    sample = x_test[i:i+1]
    label = y_test[i]

    # print(sample[0])
    # result = convert_list_to_string(sample[0])
    result = convert_list_to_simple_string(sample[0])
    print(f"Label: {label}")
    print(result)