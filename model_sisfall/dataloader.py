import torch
from torch.utils.data import Dataset, DataLoader
import os
import pandas as pd
import glob
import matplotlib.pyplot as plt
from utils import lc_sampling_fast
import constants

class SisFallDatasetWindows(Dataset):
    def __init__(self, dataset_path):
        self.data_files = sorted(glob.glob(dataset_path+'/*.csv'))

    def __len__(self):
        return len(self.data_files)
    
    def __getitem__(self, idx):

        data_file = self.data_files[idx]
        df = pd.read_csv(data_file)

        # print(df.head())
        
        data = torch.tensor(df[['a1x', 'a1y', 'a1z']].values, dtype=torch.float32)
        labels = torch.tensor(df['label'].values, dtype=torch.float32)

        # data = torch.permute(data,[1,0])
        
        # Down Sampling
        original_sampling_rate = 200
        new_sampling_rate = 100
        num_samples = int(original_sampling_rate/new_sampling_rate)
        data = data[::num_samples,:]
        labels = labels[::num_samples]

        # if len(torch.unique(labels)) > 1:
        #     print(torch.unique(labels))
        #     print(labels)
        #     print(torch.sum(labels)/len(labels))
        #     print(torch.mean(labels))

        if torch.mean(labels) >= 0.5:
            label = 1
        else:
            label = 0

        return data, label
    

class SisFallDatasetChunks(Dataset):
    def __init__(self, dataset_path):
        self.data_files = sorted(glob.glob(dataset_path+'/*.csv'))

    def __len__(self):
        return len(self.data_files)
    
    def __getitem__(self, idx):

        data_file = self.data_files[idx]
        df = pd.read_csv(data_file)

        # print(df.head())
        
        data = torch.tensor(df[['a1x', 'a1y', 'a1z']].values, dtype=torch.float32)
        labels = torch.tensor(df['label'].values, dtype=torch.float32)

        # data = torch.permute(data,[1,0])
        
        # Down Sampling
        original_sampling_rate = 200
        new_sampling_rate = 100
        num_samples = int(original_sampling_rate/new_sampling_rate)
        data = data[::num_samples,:]
        labels = labels[::num_samples]


        return data, labels


if __name__=="__main__":

    data_path = '/Users/archit/Documents/Projects/StreamingSNN-HARDetection/sisfall_processed_data/train_windows'
    dataset = SisFallDatasetWindows(data_path)
    print(len(dataset))
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True, drop_last=True)
    print(len(dataloader))
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

    for _, (window, label) in enumerate(dataloader):
        # print(f'Shape of Sample Idx: {sample_idx.shape}')
        # print(f'Shape of Sample: {sample.shape}')
        print(f'Shape of Chunk Data: {window.shape}, Label: {label}')
        spikes_up, spikes_down = lc_sampling_fast(window, n_levels=constants.NUM_LEVELS)
        encoded_input = torch.cat([spikes_up, spikes_down], dim=2)
        # print(spikes_up.shape)
        # print(spikes_down.shape)
        # print(encoded_input.shape)
        plt.rcParams["figure.figsize"] = [20, 5]
        plt.subplot(2,1,1)
        plt.plot(window[0,:,0].cpu())
        plt.title(f'Label: {label.item()}')
        # plt.plot(label[0,:])
        plt.ylim([0,1])

        plt.subplot(2,1,2)
        plt.plot(spikes_up[:,0,0].cpu(), color='red')
        plt.plot(spikes_down[:,0,0].cpu(), color='blue')

        plt.show()
        plt.close()
        

# if __name__=="__main__":

#     data_path = '/Users/archit/Documents/Projects/StreamingSNN-HARDetection/sisfall_processed_data/test'
#     dataset = SisFallDatasetChunks(data_path)
#     dataloader = DataLoader(dataset, batch_size=1, shuffle=True, drop_last=True)
#     print(len(dataloader))
#     device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

#     for _, (chunk_data, label) in enumerate(dataloader):
#         # print(f'Shape of Sample Idx: {sample_idx.shape}')
#         # print(f'Shape of Sample: {sample.shape}')
#         print(f'Shape of Chunk Data: {chunk_data.shape}, Shape of Labels: {label.shape}')
#         print(torch.sum(label))

#         # B, T, C = chunk_data.shape

#         # sampling_rate = 100 #Hz
#         # window_size = int(0.5 * sampling_rate)
#         # window_slide = int((1-0.5) * window_size)

#         # for start in range(0, T-window_size+1, window_slide):
#         #     end = start + window_size
#         #     window = chunk_data[0, start:end, :]
#         #     label_window = label[0, start:end]

#         #     plt.plot(window[:,0])
#         #     plt.plot(window[:,1])
#         #     plt.plot(window[:,2])
#         #     plt.ylim([0,1])
#         #     plt.show()
#         #     plt.close()



#         #     if torch.mean(label_window)>0.5:
#         #         plt.title('Label: 1')
#         #     else:
#         #         plt.title('Label: 0')

#         plt.rcParams["figure.figsize"] = [20, 5]
#         plt.plot(chunk_data[0,4000:6000,0])
#         plt.plot(chunk_data[0,4000:6000,1])
#         plt.plot(chunk_data[0,4000:6000,2])
#         plt.plot(label[0,4000:6000])
#         plt.ylim([0,1])
#         plt.show()
#         plt.close()

#         # if torch.mean(label)>0.5:
#         #     plt.title('Label: 1')
#         # else:
#         #     plt.title('Label: 0')