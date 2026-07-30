import os 
import sys
import copy
import numpy as np
import pandas as pd
import torch 
from torch.utils.data import DataLoader
from dataloader import KFallDataset
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from spikingjelly.activation_based import monitor, neuron, functional
import constants
from models import LIF_SNN
from utils import delta_encoding, rate

# Device setup
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


# Test dataset setup
test_dataset = KFallDataset(dataset_path='/common/home/users/a/architm/Chunking_x_Streaming_SNNs/datasets/kfall_dataset/test', 
                           sampling_rate=constants.SAMPLING_RATE, 
                           window_size=constants.WINDOW_SIZE, 
                           window_slide=constants.WINDOW_SLIDE, 
                           windowing=True,
                           plotting=True)
test_loader = DataLoader(test_dataset, 
                        batch_size=constants.VAL_BATCH_SIZE, 
                        shuffle=False, 
                        drop_last=True)

checkpoint_path = f'/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/saves/chunk_snn_model_lif682_win{constants.WINDOW_SIZE:02d}sample.pt'
save_dir = f"/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/results/chunk_snn_model_lif682_win{constants.WINDOW_SIZE:02d}sample"


# Directory to save plots
os.makedirs(save_dir, exist_ok=True)

snn_model = LIF_SNN(time_steps=constants.TIME_STEPS_PER_SAMPLE, v_reset=constants.V_RESET, bias=constants.BIAS, input_features=constants.INPUT_FEATURES)
snn_model = snn_model.to(device)
snn_model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
print(snn_model)
for p in snn_model.parameters():
    print(p)


# Setup Spike Monitor
spike_seq_monitor = monitor.OutputMonitor(snn_model, neuron.ParametricLIFNode)

records = []
spike_record = []
label_record = []

total_spike_count = 0.0

snn_model.eval()
with torch.no_grad():
    for _, (window, target, chunk_idx, window_idx) in enumerate(test_loader):
        window = delta_encoding(window, delta_pos_prob=constants.DELTA_POS_PROB, delta_neg_prob=constants.DELTA_NEG_PROB)
        window = window.to(device)
        target = target.to(device)

        for i in range(constants.WINDOW_SIZE):
            input = window[:, i, :]
            encoded_input = rate(input, num_steps=constants.TIME_STEPS_PER_SAMPLE)
            spk = snn_model(encoded_input)
        
        records.append({
            "chunk_idx" : chunk_idx.item(),
            "window_idx" : window_idx.item(),
            "spikes": [torch.cat(spike_seq_monitor['mlp.1']), torch.cat(spike_seq_monitor['mlp.3'])],
            "label" : target.item()
        })
        # print(f"Done- Chunk:{chunk_idx}, Window: {window_idx}")
        
        spike_seq_monitor.clear_recorded_data()
        functional.reset_net(snn_model)

spike_seq_monitor.remove_hooks()
del spike_seq_monitor



records_df = pd.DataFrame(records)
# print(records_df.head())
spike_record = []
label_record = []

for chunk_id, group in records_df.groupby('chunk_idx'):
    sorted_group = group.sort_values('window_idx')
    chunk_spikes = sorted_group['spikes'].tolist()  # list of [2 layers] per window

    # Transpose list of [951][2][tensor] into [2][951][tensor]
    layer_wise = list(zip(*chunk_spikes))  # Now a list of 2 layers, each with 951 tensors
    layer_wise = [list(layer) for layer in layer_wise]  # Convert tuples to lists

    spike_record.append(layer_wise)

    label_record_chunk = sorted_group['label'].tolist()
    label_record.append(label_record_chunk)

# # Check the shapes
# print(len(spike_record))       # 2 chunks
# print(len(spike_record[0]))    # 2 layers
# print(len(spike_record[0][0])) # 951 windows
# print(spike_record[0][0][0].shape)  # torch.Size([500, 1, 8])

# print(len(label_record))
# print(len(label_record[0]))



for chunk_idx in range(len(spike_record)):
    print(f"Chunk ID: {chunk_idx:02d}")
    spike_record_chunk = spike_record[chunk_idx]
    label_record_chunk = label_record[chunk_idx]

    # print(len(spike_record_chunk[-1][0]))
    # print(type(spike_record_chunk[-1][0]))
    # print(len(label_record_chunk))
    # print("----")

    output_layer_spikes = torch.stack(spike_record_chunk[-1])
    # print(len(output_layer_spikes))
    # print(output_layer_spikes.shape)

    prediction_record_chunk = []
    output_spike_count_record_chunk = []
    for sample_idx in range(0,len(label_record_chunk),constants.WINDOW_SLIDE):
        output_spike_record_window = output_layer_spikes[max(0,sample_idx-constants.WINDOW_SIZE):sample_idx]
        output_spike_count_window = output_spike_record_window.reshape(-1, output_spike_record_window.shape[-1]).sum(dim=0)
        prediction_record_chunk.append(torch.argmax(output_spike_count_window).item())

        output_spike_record_sample = output_layer_spikes[sample_idx]
        output_spike_count_sample = output_spike_record_sample.reshape(-1, output_spike_record_sample.shape[-1]).sum(dim=0)
        output_spike_count_record_chunk.append(output_spike_count_sample.cpu().numpy())


    # print(output_spike_count_record_chunk)

    

    # Plotting the predictions
    # samples_chunk = np.arange(len(prediction_record_chunk))
    samples_chunk = np.arange(constants.WINDOW_SIZE, constants.WINDOW_SIZE + len(prediction_record_chunk))
    colors_chunk = ['blue' if prediction == 0 else 'red' for prediction in prediction_record_chunk]

    # Create figure
    plt.figure(figsize=(40, 10))
    plt.scatter(samples_chunk, prediction_record_chunk, color=colors_chunk, marker='o', label='Predicted Label')

    plt.fill_between(range(len(label_record_chunk)), -0.1, 1.1,
                    where=np.array(label_record_chunk) == 1,
                    color='lightcoral', alpha=0.3, step='pre')
    plt.fill_between(range(len(label_record_chunk)), -0.1, 1.1,
                    where=np.array(label_record_chunk) == 0,
                    color='lightblue', alpha=0.3, step='pre')
    
    legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=10, label='Prediction: 0'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='Prediction: 1'),
            Line2D([0], [0], color='lightblue', lw=4, label='Actual Label: 0'),
            Line2D([0], [0], color='lightcoral', lw=4, label='Actual Label: 1')
        ]
    plt.legend(handles=legend_elements, loc='lower right', prop={'size': 20})

    plt.xlabel("Sample", fontdict={'size': 30})
    plt.xlim(-10, 1150)
    plt.xticks(fontsize=24)  # X-axis numbers

    plt.ylabel("Predicted Label", fontdict={'size': 30})
    plt.ylim(-0.2,1.2)
    plt.yticks(fontsize=24)  # Y-axis numbers
    plt.title(f"Predictions for Chunk {chunk_idx} Memory {constants.WINDOW_SIZE}", fontdict={'size': 36})

    save_path = os.path.join(save_dir, f"predictions_chunk_{chunk_idx}_window_size_{constants.WINDOW_SIZE}.png")
    plt.savefig(save_path)
    plt.close()



    # Plotting the Output Spikes
    # Convert to numpy array and extract both neurons
    output_spike_count_record_chunk = np.asarray(output_spike_count_record_chunk)
    neuron0 = output_spike_count_record_chunk[:, 0]  # Neuron 0 spikes
    neuron1 = output_spike_count_record_chunk[:, 1]  # Neuron 1 spikes

    # samples_chunk = np.arange(len(neuron0))
    samples_chunk = np.arange(constants.WINDOW_SIZE, constants.WINDOW_SIZE + len(neuron0))

    # Create figure with 2 vertical subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(40, 20), sharex=True)

    # --- Plot Neuron 0 ---
    ax1.bar(samples_chunk, neuron0, color='steelblue', alpha=0.8, label='Neuron 0 Spikes')
    ax1.fill_between(range(len(label_record_chunk)), -1, np.max(neuron0)+1,
                    where=np.array(label_record_chunk) == 1,
                    color='lightcoral', alpha=0.3, step='pre')
    ax1.fill_between(range(len(label_record_chunk)), -1, np.max(neuron0)+1,
                    where=np.array(label_record_chunk) == 0,
                    color='lightblue', alpha=0.3, step='pre')

    ax1.set_ylabel("Spike Count", fontsize=30)
    ax1.set_title("Neuron 0 Activity", fontsize=36)
    ax1.tick_params(axis='both', labelsize=24)
    ax1.grid(True, alpha=0.2)

    # --- Plot Neuron 1 ---
    ax2.bar(samples_chunk, neuron1, color='firebrick', alpha=0.8, label='Neuron 1 Spikes')
    ax2.fill_between(range(len(label_record_chunk)), -1, np.max(neuron1)+1,
                    where=np.array(label_record_chunk) == 1,
                    color='lightcoral', alpha=0.3, step='pre')
    ax2.fill_between(range(len(label_record_chunk)), -1, np.max(neuron1)+1,
                    where=np.array(label_record_chunk) == 0,
                    color='lightblue', alpha=0.3, step='pre')

    ax2.set_xlabel("Sample", fontsize=30)
    ax2.set_ylabel("Spike Count", fontsize=30)
    ax2.set_title("Neuron 1 Activity", fontsize=36)
    ax2.tick_params(axis='both', labelsize=24)
    ax2.grid(True, alpha=0.2)

    # Shared legend
    legend_elements = [
        Line2D([0], [0], color='steelblue', lw=4, label='Neuron 0'),
        Line2D([0], [0], color='firebrick', lw=4, label='Neuron 1'),
        Line2D([0], [0], color='lightblue', lw=10, label='Actual Label: 0'),
        Line2D([0], [0], color='lightcoral', lw=10, label='Actual Label: 1')
    ]
    fig.legend(handles=legend_elements, loc='upper right', prop={'size': 24})

    plt.suptitle(f"Spike Counts for Chunk {chunk_idx} (Window Size: {constants.WINDOW_SIZE})", 
                fontsize=40, y=1.02)
    plt.tight_layout()

    save_path = os.path.join(save_dir, f"output_spike_count_chunk_{chunk_idx}_window_size_{constants.WINDOW_SIZE}.png")
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

    print(f"Output Spike Counts:\n\tNeuron 0 Spike Count = {np.sum(output_spike_count_record_chunk[:, 0])}\n\tNeuron 1 Spike Count = {np.sum(output_spike_count_record_chunk[:, 1])}\n\tTotal Output Spike Count = {np.sum(output_spike_count_record_chunk)}")




    # Plotting the Total Spikes
    layer1_spike_count_chunk = torch.stack(spike_record_chunk[0])
    layer2_spike_count_chunk = torch.stack(spike_record_chunk[1])
    total_spike_count_record_chunk = (torch.sum(layer1_spike_count_chunk, dim=(1,2,3)) + torch.sum(layer2_spike_count_chunk, dim=(1,2,3))).cpu().numpy()
    # total_spike_count_record_chunk = np.asarray(output_spike_count_record_chunk)


    # samples_chunk = np.arange(len(total_spike_count_record_chunk))
    samples_chunk = np.arange(constants.WINDOW_SIZE, constants.WINDOW_SIZE + len(total_spike_count_record_chunk))

    # Create figure with 2 vertical subplots
    fig, ax1 = plt.subplots(1, 1, figsize=(40, 10), sharex=True)

    # --- Plot Neuron 0 ---
    ax1.bar(samples_chunk, total_spike_count_record_chunk, color='black', alpha=0.8, label='Spike Count')
    ax1.fill_between(range(len(label_record_chunk)), -1, np.max(total_spike_count_record_chunk)+1,
                    where=np.array(label_record_chunk) == 1,
                    color='lightcoral', alpha=0.3, step='pre')
    ax1.fill_between(range(len(label_record_chunk)), -1, np.max(total_spike_count_record_chunk)+1,
                    where=np.array(label_record_chunk) == 0,
                    color='lightblue', alpha=0.3, step='pre')

    ax1.set_ylabel("Spike Count", fontsize=30)
    # ax1.set_title("Neuron 0 Activity", fontsize=36)
    ax1.tick_params(axis='both', labelsize=24)
    ax1.grid(True, alpha=0.2)


    # Shared legend
    legend_elements = [
        Line2D([0], [0], color='black', lw=4, label='Spike Count'),
        Line2D([0], [0], color='lightblue', lw=10, label='Actual Label: 0'),
        Line2D([0], [0], color='lightcoral', lw=10, label='Actual Label: 1')
    ]
    fig.legend(handles=legend_elements, loc='upper right', prop={'size': 24})

    plt.suptitle(f"Total Spike Counts for Chunk {chunk_idx} (Window Size: {constants.WINDOW_SIZE})", 
                fontsize=40, y=1.02)
    plt.tight_layout()

    save_path = os.path.join(save_dir, f"total_spike_count_chunk_{chunk_idx}_window_size_{constants.WINDOW_SIZE}.png")
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

    print(f"Total Spike Count = {np.sum(total_spike_count_record_chunk)}")
    total_spike_count += np.sum(total_spike_count_record_chunk)
    print("\n============\n")


print(f"Average Spike Count Per Chunk = {total_spike_count/28}")
    






