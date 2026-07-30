import constants
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
import torch
import os
from spikingjelly.clock_driven import functional
from utils import delta_encoding, rate
from torch.utils.data import DataLoader
from dataloader import KFallDataset
from models import LIF_SNN

# Device setup
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

# Dataset and loader
test_dataset = KFallDataset(
    dataset_path='/common/home/users/a/architm/Chunking_x_Streaming_SNNs/datasets/kfall_dataset/test',
    sampling_rate=constants.SAMPLING_RATE,
    window_size=constants.WINDOW_SIZE,
    window_slide=constants.WINDOW_SLIDE,
    windowing=True,
    plotting=True
)
test_loader = DataLoader(
    test_dataset,
    batch_size=constants.VAL_BATCH_SIZE,
    shuffle=False,
    drop_last=True
)

# Model loading
checkpoint_path = f'/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/saves/chunk_snn_model_lif682_win{constants.WINDOW_SIZE:02d}samples.pt'
save_dir = f"/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/results/chunk_snn_model_lif682_win{constants.WINDOW_SIZE:02d}samples"
os.makedirs(save_dir, exist_ok=True)

snn_model = LIF_SNN(
    time_steps=constants.TIME_STEPS_PER_SAMPLE,
    v_reset=constants.V_RESET,
    bias=constants.BIAS,
    input_features=constants.INPUT_FEATURES
).to(device)
snn_model.load_state_dict(torch.load(checkpoint_path, weights_only=True))

snn_model.eval()
chunk_predictions = {}
chunk_labels = {}

# Initialize for chunk-wise spike tracking
current_chunk_id = None
chunk_spike_memory = []
chunk_preds = []
chunk_true_labels = []

total_spikes = 0

with torch.no_grad():
    for _, (window, target, chunk_idx, _) in enumerate(test_loader):
        chunk_id = chunk_idx.item()

        # Check if we moved to a new chunk
        if current_chunk_id is not None and chunk_id != current_chunk_id:
            # Plot the previous chunk
            chunk_spike_memory_tensor = torch.cat(chunk_spike_memory, dim=0)  # shape: (samples, 2)
            spike_counts = chunk_spike_memory_tensor.cpu().numpy()
            total_chunk_spikes = np.sum(spike_counts)

            print(f"Total spikes for chunk {current_chunk_id}: {int(total_chunk_spikes)}")
            total_spikes += total_chunk_spikes

            x = np.arange(len(spike_counts))

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(30, 10), sharex=True)

            # Neuron 0
            ax1.bar(x, spike_counts[:, 0], color='gray', edgecolor='black')
            ax1.set_ylabel("Neuron 0 Spike Count")
            ax1.set_title(f"Chunk {current_chunk_id} - Neuron 0")

            # Neuron 1
            ax2.bar(x, spike_counts[:, 1], color='gray', edgecolor='black')
            ax2.set_ylabel("Neuron 1 Spike Count")
            ax2.set_title(f"Chunk {current_chunk_id} - Neuron 1")
            ax2.set_xlabel("Sample")

            # Add label background
            for i, label in enumerate(chunk_true_labels):
                for ax in (ax1, ax2):
                    ax.axvspan(i - 0.5, i + 0.5, color='lightcoral' if label == 1 else 'lightblue', alpha=0.3)

            save_path = os.path.join(save_dir, f"spike_counts_chunk_{current_chunk_id}.png")
            plt.savefig(save_path)
            plt.close()

            # Reset chunk data
            chunk_spike_memory = []
            chunk_preds = []
            chunk_true_labels = []

        current_chunk_id = chunk_id

        # Forward pass
        window = delta_encoding(window, delta_pos_prob=constants.DELTA_POS_PROB, delta_neg_prob=constants.DELTA_NEG_PROB)
        window = window.to(device)
        target = target.to(device)

        spike_memory = torch.zeros((constants.WINDOW_SIZE * constants.TIME_STEPS_PER_SAMPLE, constants.VAL_BATCH_SIZE, 2), device=device)

        for i in range(constants.WINDOW_SIZE):
            input = window[:, i, :]
            encoded_input = rate(input, num_steps=constants.TIME_STEPS_PER_SAMPLE)
            spk = snn_model(encoded_input)

            spike_memory = torch.roll(spike_memory, shifts=-constants.TIME_STEPS_PER_SAMPLE, dims=0)
            spike_memory[-constants.TIME_STEPS_PER_SAMPLE:, :, :] = spk

        # Store prediction
        spike_sum = torch.sum(spike_memory[:, 0, :], dim=0).cpu().numpy()
        predicted_label = int(np.argmax(spike_sum))

        chunk_preds.append(predicted_label)
        chunk_true_labels.append(target.item())

        # Store spike count from memory
        spike_count_per_sample = torch.sum(spike_memory, dim=0).squeeze(0)  # shape: (2,)
        chunk_spike_memory.append(spike_count_per_sample.unsqueeze(0))  # shape: (1, 2)

        functional.reset_net(snn_model)

    # Plot last chunk
    if chunk_spike_memory:
        chunk_spike_memory_tensor = torch.cat(chunk_spike_memory, dim=0)
        spike_counts = chunk_spike_memory_tensor.cpu().numpy()
        total_chunk_spikes = np.sum(spike_counts)
        print(f"Total spikes for chunk {current_chunk_id}: {int(total_chunk_spikes)}")
        total_spikes += total_chunk_spikes

        x = np.arange(len(spike_counts))
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(30, 10), sharex=True)

        ax1.bar(x, spike_counts[:, 0], color='gray', edgecolor='black')
        ax1.set_ylabel("Neuron 0 Spike Count")
        ax1.set_title(f"Chunk {current_chunk_id} - Neuron 0")

        ax2.bar(x, spike_counts[:, 1], color='gray', edgecolor='black')
        ax2.set_ylabel("Neuron 1 Spike Count")
        ax2.set_title(f"Chunk {current_chunk_id} - Neuron 1")
        ax2.set_xlabel("Sample")

        for i, label in enumerate(chunk_true_labels):
            for ax in (ax1, ax2):
                ax.axvspan(i - 0.5, i + 0.5, color='lightcoral' if label == 1 else 'lightblue', alpha=0.3)

        save_path = os.path.join(save_dir, f"spike_counts_chunk_{current_chunk_id}.png")
        plt.savefig(save_path)
        plt.close()

print(f"Total spikes across all chunks: {int(total_spikes)}")
