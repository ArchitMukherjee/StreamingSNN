import constants
import torch
from torch.utils.data import Dataset, DataLoader
import glob
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from utils import delta_encoding, rate, lc_sampling

class KFallDataset(Dataset):
    def __init__(self, dataset_path, sampling_rate, window_size, window_slide, windowing=True, plotting=False):
        self.data_files = sorted(glob.glob(dataset_path+'/*.csv'))
        self.window_size = window_size # Window size in num samples
        self.window_slide = window_slide # Window slide in num samples
        self.original_sampling_rate = 100 # Hz
        self.sampling_rate = sampling_rate
        self.windowing = windowing
        self.plotting = plotting
        self.data = []
        for file_path in self.data_files:
            df = pd.read_csv(file_path)
            # Ensure all positive labels become 1
            if 'Label' in df.columns:
                df['Label'] = (df['Label'] > 0).astype(int)  # Convert to binary (0 or 1)
            df = df.iloc[::(self.original_sampling_rate//self.sampling_rate)].reset_index(drop=True)
            self.data.append(df)
        self.num_files = len(self.data)
        self.num_samples_per_file = len(self.data[0])
    
    def __len__(self):
        if self.windowing:
            # return self.num_files*(self.num_samples_per_file - self.window_size + self.window_slide)
            return self.num_files*((self.num_samples_per_file - self.window_size)//self.window_slide+1)  
        else:
            return self.num_files
    
    def __getitem__(self, idx):
        if self.windowing:
            file_idx = idx // ((self.num_samples_per_file - self.window_size)//self.window_slide+1)
            window_idx = idx - (file_idx * ((self.num_samples_per_file - self.window_size)//self.window_slide+1)) + self.window_size

            window_data = self.data[file_idx].iloc[window_idx-self.window_size:window_idx]
            window = torch.tensor(window_data[['AccX','AccY','AccZ']].values, dtype=torch.float)
            labels = torch.tensor(window_data['Label'].values, dtype=torch.float)
            label = labels[-1]
            
            if not self.plotting:
                return window, label
            else:
                return window, label, file_idx, window_idx
    
        else:
            file_data = self.data[idx]
            file = torch.tensor(file_data[['AccX','AccY','AccZ']].values, dtype=torch.float)
            labels = torch.tensor(file_data['Label'].values, dtype=torch.float)

            return file, labels


# if __name__ == "__main__":
#     # train_dataset = KFallDataset(dataset_path='/common/home/users/a/architm/Chunking_x_Streaming_SNNs/datasets/kfall_dataset/train', sampling_rate=constants.SAMPLING_RATE, window_size=constants.WINDOW_SIZE, window_slide=constants.WINDOW_SLIDE, windowing=True, plotting=True)
#     # train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False, drop_last=True)
    
#     # print(len(train_loader))

#     # for window, label, file_idx, window_idx in train_loader:
#     #     print(f"Window size: {window.shape} | Label: {label} | File index: {file_idx} | Window idx: {window_idx}")
    

#     test_dataset = KFallDataset(dataset_path='/common/home/users/a/architm/Chunking_x_Streaming_SNNs/datasets/kfall_dataset/test', sampling_rate=constants.SAMPLING_RATE, window_size=constants.WINDOW_SIZE, window_slide=constants.WINDOW_SLIDE, windowing=False)
#     test_loader = DataLoader(test_dataset, batch_size=constants.VAL_BATCH_SIZE, shuffle=False, drop_last=True)
    
#     # print(len(test_loader))
#     # for chunk, label in test_loader:
#     #     print(f"Window size: {chunk.shape} | Label size: {label.shape}")

#     # Create directory for saving plots
#     os.makedirs('/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/test_data_plots', exist_ok=True)

#     print(f"Total chunks to plot: {len(test_loader)}")

#     for chunk_idx, (chunk, label) in enumerate(test_loader):
#         print(f"chunk.shape: {chunk.shape}")
#         chunk_delta = delta_encoding(chunk, delta_pos_prob=constants.DELTA_POS_PROB, delta_neg_prob=constants.DELTA_NEG_PROB)
#         chunk_delta = lc_sampling(chunk, num_thresholds=17)
#         print(f"chunk_delta.shape{chunk_delta.shape}")
#         sample_record = []
#         for idx in range(len(chunk_delta[0])):
#             sample = chunk_delta[:,idx,:]
#             print(f"sample.shape: {sample.shape}")
#             sample = rate(sample, num_steps=constants.TIME_STEPS_PER_SAMPLE)
#             print(f"sample.shape: {sample.shape}")
#             sample_record.append(sample)
#             # print(sample.shape)
#         # print(len(sample_record))
#         chunk_samples = torch.cat(sample_record, dim=0)
#         # print(chunk_samples.shape)

#         time_steps = np.arange(chunk_samples.shape[0])
        
#         # plt.figure(figsize=(12, 6))
#         # plt.plot(chunk[0,:,0])
#         # plt.plot(label[0,:])
        
#         # plt.title(f'Chunk {chunk_idx}')
#         # plt.xlabel('Time samples')
#         # plt.ylabel('Amplitude')

#         fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=False)

#         # First subplot
#         axs[0].plot(chunk[0, :, 0], label='Signal')
#         axs[0].plot(label[0, :], label='Label', linestyle='--')
#         axs[0].set_title(f'Chunk {chunk_idx}')
#         axs[0].set_xlabel('Time Steps')
#         axs[0].set_xlim(0, len(chunk[0]))
#         axs[0].set_ylabel('Amplitude')
#         axs[0].legend()
#         axs[0].grid(True)
#         chunk_samples[:, 0, 0]

#         axs[1].vlines(time_steps, 0, chunk_samples[:, 0, 0], color='red', linewidth=0.05, label='Positive Spikes')
#         axs[1].vlines(time_steps, 0, chunk_samples[:, 0, 1], color='blue', linewidth=0.05, label='Negative Spikes')
#         axs[1].set_title(f'Encoded Chunk {chunk_idx} - Spike Plot')
#         axs[1].set_xlabel('Time Steps')
#         axs[1].set_xlim(0, len(time_steps))
#         axs[1].set_ylabel('Spikes')
#         axs[1].legend()
#         axs[1].grid(True)
        
#         # Save plot
#         plot_path = f'/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/test_data_plots/chunk_{chunk_idx:04d}.png'  # 4-digit zero padding
#         plt.savefig(plot_path, bbox_inches='tight')
#         plt.close()

#     print(f"All {len(test_loader)} plots saved to 'test_data_plots' directory")


if __name__ == "__main__":
    train_dataset = KFallDataset(dataset_path='/common/home/users/a/architm/Chunking_x_Streaming_SNNs/datasets/kfall_dataset/train', sampling_rate=constants.SAMPLING_RATE, window_size=constants.WINDOW_SIZE, window_slide=constants.WINDOW_SLIDE, windowing=True, plotting=True)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False, drop_last=True)

    print(len(train_loader))

    len = 0
    num_0 = 0
    num_1 = 0
    for _, (window, target, file_idx, chunk_idx) in enumerate(train_loader):
        # print(window.shape)
        # print(f"file_idx:{file_idx.item()}")
        # print(f"chunk_idx:{chunk_idx.item()}")
        # print("----")
        if target==0:
            num_0 += 1
        else:
            num_1 += 1

        len += 1

    print(num_0)
    print(num_1)
    
    print(len)