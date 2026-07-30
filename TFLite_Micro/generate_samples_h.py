import os, glob, random
import numpy as np
import pandas as pd
import tensorflow as tf

# ----------------------------------------------------
# Your dataset loader
# ----------------------------------------------------
def load_sutd_dataset(train_dir, test_dir, sampling_rate=100):
    original_sampling_rate = 100  # Hz

    def load_split(split_dir):
        x_list, y_list = [], []
        files = sorted(glob.glob(os.path.join(split_dir, "*.csv")))
        for file in files:
            df = pd.read_csv(file)
            df = df.iloc[::(original_sampling_rate // sampling_rate)].reset_index(drop=True)
            input_features_cols = ['left', 'right']
            x = df[input_features_cols].values.astype(np.float32)
            y = df['label'].value_counts().idxmax()
            x_list.append(x)
            y_list.append(int(y))
        x_padded = tf.keras.preprocessing.sequence.pad_sequences(
            x_list, maxlen=128, padding="post", dtype="float32"
        )
        return np.array(x_padded, dtype=np.float32), np.array(y_list, dtype=np.int32)

    train_x, train_y = load_split(train_dir)
    test_x, test_y = load_split(test_dir)
    return (train_x, train_y), (test_x, test_y)

# ----------------------------------------------------
# Generate samples.h
# ----------------------------------------------------
def save_to_header(x, y, output_path="samples.h", num_samples=100):
    # Balance dataset: 50 of label0, 50 of label1
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    n_each = num_samples // 2
    chosen_idx = np.concatenate([
        np.random.choice(idx0, n_each, replace=False),
        np.random.choice(idx1, n_each, replace=False)
    ])
    np.random.shuffle(chosen_idx)

    x_sel = x[chosen_idx]
    y_sel = y[chosen_idx]

    with open(output_path, "w") as f:
        f.write("#ifndef SAMPLES_H_\n#define SAMPLES_H_\n\n")
        f.write(f"#define NUM_SAMPLES {len(x_sel)}\n\n")

        f.write("static const float samples[NUM_SAMPLES][128*2] = {\n")
        for i, sample in enumerate(x_sel):
            flat = sample.flatten()
            arr_str = ", ".join([f"{v:.6f}" for v in flat])
            f.write(f"  {{{arr_str}}}")
            if i < len(x_sel) - 1:
                f.write(",\n")
            else:
                f.write("\n")
        f.write("};\n\n")

        labels_str = ", ".join(map(str, y_sel.tolist()))
        f.write(f"static const int labels[NUM_SAMPLES] = {{{labels_str}}};\n\n")
        f.write("#endif // SAMPLES_H_\n")

    print(f"✅ Saved {len(x_sel)} samples to {output_path}")


if __name__ == "__main__":
    train_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/train"
    test_dir = "/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/test"

    (_, _), (test_x, test_y) = load_sutd_dataset(train_dir, test_dir)
    save_to_header(test_x, test_y, output_path="samples.h", num_samples=100)
