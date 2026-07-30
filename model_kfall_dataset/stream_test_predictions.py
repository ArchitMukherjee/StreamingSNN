import constants
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
import os
from utils import mse_count_loss, accuracy_rate
from torch.utils.data import DataLoader
from dataloader import KFallDataset
from utils import delta_encoding, rate
from models import LIF_SNN
import sys 

# Device setup
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

# # Parameters
# num_steps = 10
# val_batch_size = 1
# memory_size = 10
# sampling_rate = 100

# v_reset = None
# bias = True

# delta_pos_prob = 0.7
# delta_neg_prob = 0.01

test_dataset = KFallDataset(dataset_path='/common/home/users/a/architm/Chunking_x_Streaming_SNNs/datasets/kfall_dataset/test', 
                           sampling_rate=constants.SAMPLING_RATE, 
                           window_size=constants.WINDOW_SIZE, 
                           window_slide=constants.WINDOW_SLIDE, 
                           windowing=False)
test_loader = DataLoader(test_dataset, 
                        batch_size=constants.VAL_BATCH_SIZE, 
                        shuffle=False, 
                        drop_last=True)

# val_dataset_weights = torch.tensor([0.6597, 2.0654], device=device)
# val_loss_function = mse_count_loss(correct_rate=0.7, incorrect_rate=0.3, weight=val_dataset_weights)

checkpoint_path = f'/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/saves/stream_snn_model_lif682_win{constants.WINDOW_SIZE:02d}sample.pt'
save_dir = f"/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/results/stream_snn_model_lif682_win{constants.WINDOW_SIZE:02d}sample"

# Directory to save plots
os.makedirs(save_dir, exist_ok=True)

snn_model = LIF_SNN(time_steps=constants.TIME_STEPS_PER_SAMPLE, v_reset=constants.V_RESET, bias=constants.BIAS, input_features=constants.INPUT_FEATURES)
snn_model = snn_model.to(device)
snn_model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
print(snn_model)
for p in snn_model.parameters():
    print(p)

snn_model.eval()
with torch.no_grad():

    for chunk_id, (chunks, labels) in enumerate(test_loader):
        spike_memory = torch.zeros((constants.WINDOW_SIZE * constants.TIME_STEPS_PER_SAMPLE, constants.VAL_BATCH_SIZE, 2), device=device)
        
        chunks = chunks.to(device=device)
        chunks = delta_encoding(chunks, delta_pos_prob=constants.DELTA_POS_PROB, delta_neg_prob=constants.DELTA_NEG_PROB)
        labels = labels.to(device=device)

        spike_counts = []
        label_values = []
        predictions = []

        for idx in range(len(chunks[0])):
            sample = chunks[:, idx, :]
            sample = rate(sample, num_steps=constants.TIME_STEPS_PER_SAMPLE)
            # sample = torch.permute(sample, (1, 0, 2))
            target = labels[:, idx]

            spk = snn_model(sample)

            spike_memory = torch.roll(spike_memory, shifts=-constants.TIME_STEPS_PER_SAMPLE, dims=0)
            spike_memory[-constants.TIME_STEPS_PER_SAMPLE:, :, :] = spk

            spike_sum = torch.sum(spike_memory[:, 0, :], dim=0).cpu().numpy()
            spike_counts.append(spike_sum)
            label_values.append(target.cpu().item())
            predictions.append(np.argmax(spike_sum))

        spike_counts = np.array(spike_counts)
        x = np.arange(len(spike_counts))

        fig, ax = plt.subplots(figsize=(50, 5))
        
        # Plot predictions as a scatter plot with colors
        colors = ['blue' if prediction == 0 else 'red' for prediction in predictions]
        ax.scatter(x, predictions, color=colors, marker='o', label='Predicted Label')
        
        # Change background color based on label
        for i, label in enumerate(label_values):
            ax.axvspan(i - 0.5, i + 0.5, color='lightcoral' if label == 1 else 'lightblue', alpha=0.3)
        
        # Add legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=10, label='Prediction: 0'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='Prediction: 1'),
            Line2D([0], [0], color='lightblue', lw=4, label='Actual Label: 0'),
            Line2D([0], [0], color='lightcoral', lw=4, label='Actual Label: 1')
        ]
        ax.legend(handles=legend_elements, loc='lower right')
        
        ax.set_xlabel("Sample")
        ax.set_ylabel("Predicted Label")
        ax.set_title(f"Predictions for Chunk {chunk_id} Memory {constants.WINDOW_SIZE}")
        
        save_path = os.path.join(save_dir, f"predictions_chunk_{chunk_id}_memory{constants.WINDOW_SIZE}.png")
        plt.savefig(save_path)
        plt.close()




