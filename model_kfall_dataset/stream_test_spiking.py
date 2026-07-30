import constants
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
import os
from utils import mse_count_loss, accuracy_rate
from dataloader import KFallDataset
from utils import delta_encoding, rate
from models import LIF_SNN
import sys

# Device setup
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

# Dataset and DataLoader
test_dataset = KFallDataset(
    dataset_path='/common/home/users/a/architm/Chunking_x_Streaming_SNNs/datasets/kfall_dataset/test',
    sampling_rate=constants.SAMPLING_RATE,
    window_size=constants.WINDOW_SIZE,
    window_slide=constants.WINDOW_SLIDE,
    windowing=False
)
test_loader = DataLoader(
    test_dataset,
    batch_size=constants.VAL_BATCH_SIZE,
    shuffle=False,
    drop_last=True
)

# Paths and model setup
checkpoint_path = f'/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/saves/stream_snn_model_lif682_win{constants.WINDOW_SIZE:02d}sample.pt'
save_dir = f"/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/results/stream_snn_model_lif682_win{constants.WINDOW_SIZE:02d}sample"
os.makedirs(save_dir, exist_ok=True)

snn_model = LIF_SNN(
    time_steps=constants.TIME_STEPS_PER_SAMPLE,
    v_reset=constants.V_RESET,
    bias=constants.BIAS,
    input_features=constants.INPUT_FEATURES
)
snn_model = snn_model.to(device)
snn_model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
snn_model.eval()

# Total spike counter
total_spikes_all_chunks = 0

with torch.no_grad():
    for chunk_id, (chunks, labels) in enumerate(test_loader):
        spike_memory = torch.zeros((constants.WINDOW_SIZE * constants.TIME_STEPS_PER_SAMPLE, constants.VAL_BATCH_SIZE, 2), device=device)

        chunks = chunks.to(device=device)
        chunks = delta_encoding(chunks, delta_pos_prob=constants.DELTA_POS_PROB, delta_neg_prob=constants.DELTA_NEG_PROB)
        labels = labels.to(device=device)

        spike_counts = []
        label_values = []

        total_spikes_chunk = 0  # Spikes for this chunk

        for idx in range(len(chunks[0])):
            sample = chunks[:, idx, :]
            sample = rate(sample, num_steps=constants.TIME_STEPS_PER_SAMPLE)
            target = labels[:, idx]

            spk = snn_model(sample)

            # Count spikes only after warm-up
            if idx >= constants.WINDOW_SIZE:
                spk_count = torch.sum(spk, dim=0).squeeze(0).cpu().numpy()
                total_spikes_chunk += int(spk_count.sum())

            # Update spike memory
            spike_memory = torch.roll(spike_memory, shifts=-constants.TIME_STEPS_PER_SAMPLE, dims=0)
            spike_memory[-constants.TIME_STEPS_PER_SAMPLE:, :, :] = spk

            # Plotting spike count from memory
            spike_sum_plot = torch.sum(spike_memory[:, 0, :], dim=0).cpu().numpy()
            spike_counts.append(spike_sum_plot)
            label_values.append(target.cpu().item())

        spike_counts = np.array(spike_counts)
        x = np.arange(len(spike_counts))

        total_spikes_all_chunks += total_spikes_chunk
        print(f"Chunk {chunk_id}: Total spikes (excluding warm-up) = {total_spikes_chunk}")

        # Plotting
        fig, axs = plt.subplots(2, 1, figsize=(20, 8), sharex=True)

        neuron_labels = ['Neuron 1', 'Neuron 2']
        for i in range(2):
            axs[i].bar(x, spike_counts[:, i], color='gray', edgecolor='black')
            axs[i].set_ylabel(f"Spike Count ({neuron_labels[i]})")
            axs[i].set_title(f"Spike Count Histogram of Spike Memory - {neuron_labels[i]}")

            # Background shading for labels
            for j, label in enumerate(label_values):
                color = 'lightcoral' if label == 1 else 'lightblue'
                axs[i].axvspan(j - 0.5, j + 0.5, color=color, alpha=0.3)

        axs[1].set_xlabel("Sample Index")

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='lightblue', edgecolor='black', label='Actual Label: 0'),
            Patch(facecolor='lightcoral', edgecolor='black', label='Actual Label: 1')
        ]
        axs[0].legend(handles=legend_elements, loc='upper right')

        save_path = os.path.join(save_dir, f"spike_counts_chunk_{chunk_id}_memory{constants.WINDOW_SIZE}.png")
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

# Final summary
print(f"\nTotal spikes generated across all chunks (excluding warm-up): {total_spikes_all_chunks}")
