import os
import numpy as np
import pandas as pd
import glob 
import matplotlib.pyplot as plt


def min_max_normalize_df(df, cols): 
    df[cols] = (df[cols] - df[cols].min()) / (df[cols].max() - df[cols].min())
    return df

dataset_dir = "./sisfall_raw_data"

data_dir = os.path.join(dataset_dir, "SisFall_dataset")
label_dir = os.path.join(dataset_dir, "SisFall_temporally_annotated")

sampling_rate = 200

id_walking_slowly = 'D01'
id_walking_quickly = 'D02'
id_jogging_slowly = 'D03'
id_jogging_quickly = 'D04'


col_names = ["a1x", "a1y", "a1z", "a2x", "a2y", "a2z", "g1x", "g1y", "g1z"]

subject_dirs = sorted(glob.glob(os.path.join(data_dir, "SA*/")))
subject_dirs_train = subject_dirs[:17]
subject_dirs_test = subject_dirs[17:]

window_size = int(0.5 * sampling_rate)              # 0.5s window
window_slide = int((1 - 0.75) * window_size)        # 75% overlap

print(window_size)
print(window_slide)

# print(len(subject_dirs_train))
# print(len(subject_dirs_test))

output_dir = "./sisfall_processed_data"

window_idx = 0

for subject_dir in subject_dirs_train:
    # print(subject_dir)
    subject_id = subject_dir.split('/')[-2]
    print(subject_id)
    file_walking_slowly = os.path.join(subject_dir, f"{id_walking_slowly}_{subject_id}_R01.txt")
    file_walking_quickly = os.path.join(subject_dir, f"{id_walking_quickly}_{subject_id}_R01.txt")
    file_jogging_slowly = os.path.join(subject_dir, f"{id_jogging_slowly}_{subject_id}_R01.txt")
    file_jogging_quickly = os.path.join(subject_dir, f"{id_jogging_quickly}_{subject_id}_R01.txt")

    # print(file_walking_slowly)
    # print(file_walking_quickly)
    # print(file_jogging_slowly)
    # print(file_jogging_quickly)

    try:
        df_ws = pd.read_csv(file_walking_slowly, sep=",", header=None, names=col_names, engine="python")
        df_ws = df_ws.map(lambda x: int(str(x).replace(";", "")))
        df_ws['activity_idx'] = 0
        df_ws['label'] = 0

        df_wq = pd.read_csv(file_walking_quickly, sep=",", header=None, names=col_names, engine="python")
        df_wq = df_wq.map(lambda x: int(str(x).replace(";", "")))
        df_wq['activity_idx'] = 1
        df_wq['label'] = 0

        df_js = pd.read_csv(file_jogging_slowly, sep=",", header=None, names=col_names, engine="python")
        df_js = df_js.map(lambda x: int(str(x).replace(";", "")))
        df_js['activity_idx'] = 2
        df_js['label'] = 1

        df_jq = pd.read_csv(file_jogging_quickly, sep=",", header=None, names=col_names, engine="python")
        df_jq = df_jq.map(lambda x: int(str(x).replace(";", "")))
        df_jq['activity_idx'] = 3
        df_jq['label'] = 1
    
    except Exception as error:
        print(error)
        print(f"An exception occurred! Skippping Subject {subject_id}")
        continue

    # Normalization
    df_ws = min_max_normalize_df(df_ws, col_names)
    df_wq = min_max_normalize_df(df_wq, col_names)
    df_js = min_max_normalize_df(df_js, col_names)
    df_jq = min_max_normalize_df(df_jq, col_names)

    
    num_segments = 4
    df_chunk = pd.DataFrame()
    
    for i in range(0, len(df_ws), int((len(df_ws)+1)/num_segments)):
        df_chunk = pd.concat([df_chunk, df_ws[i:i+int((len(df_ws)+1)/num_segments)]], ignore_index=True)
        df_chunk = pd.concat([df_chunk, df_wq[i:i+int((len(df_wq)+1)/num_segments)]], ignore_index=True)
        df_chunk = pd.concat([df_chunk, df_js[i:i+int((len(df_js)+1)/num_segments)]], ignore_index=True)
        df_chunk = pd.concat([df_chunk, df_jq[i:i+int((len(df_jq)+1)/num_segments)]], ignore_index=True)
    
    # print(df_chunk[4997:5003])
    # print(len(df_chunk))

    # plt.rcParams["figure.figsize"] = [20, 5]
    # plt.plot(df_chunk['a1x'])
    # plt.plot(df_chunk['activity_idx'])
    # plt.show()
    # plt.close()

    output_path = os.path.join(output_dir, f"train/{subject_id}_chunk.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_chunk.to_csv(output_path, index=False)


    for start in range(0, len(df_chunk)-window_size+1, window_slide):
        end = start + window_size
        window = df_chunk[start:end]

        # plt.plot(window['a1x'])
        # plt.plot(window['activity_idx'])
        # plt.show()
        # plt.close()

        output_path_window = os.path.join(output_dir, f"train_windows/window_{window_idx:05d}_{subject_id}.csv")
        os.makedirs(os.path.dirname(output_path_window), exist_ok=True)
        window.to_csv(output_path_window, index=False)

        window_idx += 1



window_idx = 0

for subject_dir in subject_dirs_test:
    # print(subject_dir)
    subject_id = subject_dir.split('/')[-2]
    print(subject_id)
    file_walking_slowly = os.path.join(subject_dir, f"{id_walking_slowly}_{subject_id}_R01.txt")
    file_walking_quickly = os.path.join(subject_dir, f"{id_walking_quickly}_{subject_id}_R01.txt")
    file_jogging_slowly = os.path.join(subject_dir, f"{id_jogging_slowly}_{subject_id}_R01.txt")
    file_jogging_quickly = os.path.join(subject_dir, f"{id_jogging_quickly}_{subject_id}_R01.txt")

    # print(file_walking_slowly)
    # print(file_walking_quickly)
    # print(file_jogging_slowly)
    # print(file_jogging_quickly)

    try:
        df_ws = pd.read_csv(file_walking_slowly, sep=",", header=None, names=col_names, engine="python")
        df_ws = df_ws.map(lambda x: int(str(x).replace(";", "")))
        df_ws['activity_idx'] = 0
        df_ws['label'] = 0

        df_wq = pd.read_csv(file_walking_quickly, sep=",", header=None, names=col_names, engine="python")
        df_wq = df_wq.map(lambda x: int(str(x).replace(";", "")))
        df_wq['activity_idx'] = 1
        df_wq['label'] = 0

        df_js = pd.read_csv(file_jogging_slowly, sep=",", header=None, names=col_names, engine="python")
        df_js = df_js.map(lambda x: int(str(x).replace(";", "")))
        df_js['activity_idx'] = 2
        df_js['label'] = 1

        df_jq = pd.read_csv(file_jogging_quickly, sep=",", header=None, names=col_names, engine="python")
        df_jq = df_jq.map(lambda x: int(str(x).replace(";", "")))
        df_jq['activity_idx'] = 3
        df_jq['label'] = 1
    
    except Exception as error:
        print(error)
        print(f"An exception occurred! Skippping Subject {subject_id}")
        continue

    # Normalization
    df_ws = min_max_normalize_df(df_ws, col_names)
    df_wq = min_max_normalize_df(df_wq, col_names)
    df_js = min_max_normalize_df(df_js, col_names)
    df_jq = min_max_normalize_df(df_jq, col_names)

    
    num_segments = 4
    df_chunk = pd.DataFrame()
    
    for i in range(0, len(df_ws), int((len(df_ws)+1)/num_segments)):
        df_chunk = pd.concat([df_chunk, df_ws[i:i+int((len(df_ws)+1)/num_segments)]], ignore_index=True)
        df_chunk = pd.concat([df_chunk, df_wq[i:i+int((len(df_wq)+1)/num_segments)]], ignore_index=True)
        df_chunk = pd.concat([df_chunk, df_js[i:i+int((len(df_js)+1)/num_segments)]], ignore_index=True)
        df_chunk = pd.concat([df_chunk, df_jq[i:i+int((len(df_jq)+1)/num_segments)]], ignore_index=True)
    
    # print(df_chunk[4997:5003])
    # print(len(df_chunk))

    # plt.rcParams["figure.figsize"] = [20, 5]
    # plt.plot(df_chunk['a1x'])
    # plt.plot(df_chunk['activity_idx'])
    # plt.show()
    # plt.close()

    output_path = os.path.join(output_dir, f"test/{subject_id}_chunk.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_chunk.to_csv(output_path, index=False)

    for start in range(0, len(df_chunk)-window_size+1, window_slide):
        end = start + window_size
        window = df_chunk[start:end]

        # plt.plot(window['a1x'])
        # plt.plot(window['activity_idx'])
        # plt.show()
        # plt.close()

        output_path_window = os.path.join(output_dir, f"test_windows/window_{window_idx:05d}_{subject_id}.csv")
        os.makedirs(os.path.dirname(output_path_window), exist_ok=True)
        window.to_csv(output_path_window, index=False)

        window_idx += 1









    