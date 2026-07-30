from torch.utils.data import Dataset, DataLoader
import glob
import pandas as pd
import numpy as np

class SUTDDataset(Dataset):
    def __init__(self, dataset_path, sampling_rate):
        self.data_files = sorted(glob.glob(dataset_path+'/*.csv'))
        self.original_sampling_rate = 100 # Hz
        self.sampling_rate = sampling_rate

    
    def __len__(self):
        return len(self.data_files)
    
    def __getitem__(self, idx):
        file_path = self.data_files[idx]
        df = pd.read_csv(file_path)
        df = df.iloc[::(self.original_sampling_rate//self.sampling_rate)].reset_index(drop=True)

        input_features_cols = ['left', 'right']
        input = df[input_features_cols].values
        label = df['label'].value_counts().idxmax()

        return input, label