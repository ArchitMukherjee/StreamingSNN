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
from utils import delta_encoding, rate, lc_sampling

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

checkpoint_path = f'/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/saves/chunk_snn_model_lif61616822_win{constants.WINDOW_SIZE:02d}_slide{constants.WINDOW_SLIDE}_lc_sampling_lr{constants.LEARNING_RATE}_num_thresholds_{constants.NUM_THRESHOLDS}_wts_fixed.pt'
save_dir = f"/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/results/chunk_snn_model_lif61616822_win{constants.WINDOW_SIZE:02d}_slide{constants.WINDOW_SLIDE}_lc_sampling_lr{constants.LEARNING_RATE}_num_thresholds_{constants.NUM_THRESHOLDS}_wts_fixed"


# Directory to save plots
os.makedirs(save_dir, exist_ok=True)

snn_model = LIF_SNN(time_steps=constants.TIME_STEPS_PER_SAMPLE, v_reset=constants.V_RESET, bias=constants.BIAS, input_features=constants.INPUT_FEATURES)
snn_model = snn_model.to(device)
snn_model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
# print(snn_model)
# for p in snn_model.parameters():
#     print(p)


# Setup Spike Monitor
spike_seq_monitor = monitor.OutputMonitor(snn_model, neuron.ParametricLIFNode)

records = []
spike_record = []
label_record = []

total_spike_count = 0.0

snn_model.eval()
with torch.no_grad():
    for _, (window, target, chunk_idx, window_idx) in enumerate(test_loader):
        window = lc_sampling(window, num_thresholds=constants.NUM_THRESHOLDS)
        window = window.to(device)
        target = target.to(device)

        encoded_input = window.permute(1,0,2)
        spike_memory = snn_model(encoded_input)

        # for i in range(constants.WINDOW_SIZE):
        #     input = window[:, i, :]
        #     # encoded_input = rate(input, num_steps=constants.TIME_STEPS_PER_SAMPLE)
        #     spk = snn_model(encoded_input)
        # print(spike_seq_monitor['mlp.9'])
        # print(len(spike_seq_monitor['mlp.9']))
        # print(spike_seq_monitor['mlp.9'][0].shape)
        records.append({
            "chunk_idx" : chunk_idx.item(),
            "window_idx" : window_idx.item(),
            "spikes": [spike_seq_monitor['mlp.1'][0], spike_seq_monitor['mlp.3'][0], spike_seq_monitor['mlp.5'][0], spike_seq_monitor['mlp.7'][0], spike_seq_monitor['mlp.9'][0]],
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
    chunk_spikes = sorted_group['spikes'].tolist()  # list of [5 layers] per window

    # Transpose list of [951][2][tensor] into [2][951][tensor]
    layer_wise = list(zip(*chunk_spikes))  # Now a list of 5 layers, each with 951 tensors
    layer_wise = [list(layer) for layer in layer_wise]  # Convert tuples to lists

    spike_record.append(layer_wise)

    label_record_chunk = sorted_group['label'].tolist()
    label_record.append(label_record_chunk)


print(len(spike_record))
print(len(spike_record[0]))
print(len(spike_record[0][0]))
print(spike_record[0][0][0].shape)

prediction_record_per_window = []
label_record_per_window = []

for chunk_idx in range(len(spike_record)):
    # print(f"Chunk ID: {chunk_idx:02d}")
    spike_record_chunk = spike_record[chunk_idx]
    label_record_chunk = label_record[chunk_idx]

    # output_layer_spikes = torch.stack(spike_record_chunk[-1])
    output_layer_spikes = spike_record_chunk[-1]
    # print(output_layer_spikes)
    print(len(output_layer_spikes))
    # print(output_layer_spikes[0].shape)
    # print(len(label_record_chunk))

    for sample_idx in range(0,len(label_record_chunk)):
        # print(sample_idx)
        output_spike_record_window = output_layer_spikes[sample_idx]
        output_spike_record_window = output_spike_record_window.reshape(-1, output_spike_record_window.shape[-1])
        output_spike_record_window_cumsum = torch.cumsum(output_spike_record_window, dim=0)
        prediction_window = torch.argmax(output_spike_record_window_cumsum, dim=1, keepdim=True)
        print(prediction_window)
        prediction_window = prediction_window.squeeze(1).tolist()
        prediction_record_per_window.append(prediction_window)

        label = label_record_chunk[sample_idx]
        label_window = [int(label)]*constants.WINDOW_SIZE
        label_record_per_window.append(label_window)
        # print(label_window)
        # print(prediction_window)
        # print(sample_idx)
        # print("-----")

# print(len(prediction_record_per_window[0]))
# print(len(label_record_per_window[0]))

prediction_record_per_window = np.asarray(prediction_record_per_window)
label_record_per_window = np.asarray(label_record_per_window)

# print(prediction_record_per_window.shape)
# print(label_record_per_window.shape)


# print((prediction_record_per_window==label_record_per_window).astype(int))
# print((prediction_record_per_window==label_record_per_window).shape)

average_accuracy_per_window = np.mean((prediction_record_per_window==label_record_per_window).astype(int), axis=0)
print(average_accuracy_per_window.tolist())

plt.figure(figsize=(10, 4))
plt.plot(average_accuracy_per_window*100, marker='o', linestyle='-')
plt.xlabel('Time Steps')
plt.ylabel('Accuracy(%)')
plt.ylim(50.0, 100.0)
plt.title('Average Accuracy per Window Over Time')
plt.grid(True)
plt.tight_layout()

save_path = os.path.join(save_dir, f"latency_plot_window_size_{constants.WINDOW_SIZE}.png")
plt.savefig(save_path)
plt.close()

# print(average_accuracy_per_window)
# print(average_accuracy_per_window.shape)
print(f"Mean Accuracy: {np.mean(average_accuracy_per_window)}")


 