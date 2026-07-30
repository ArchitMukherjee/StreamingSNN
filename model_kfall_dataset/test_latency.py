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
save_dir = f"/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/results/latency_plot_snn_model_lif682_win{constants.WINDOW_SIZE:02d}sample"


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




prediction_record_per_window = []
label_record_per_window = []

for chunk_idx in range(len(spike_record)):
    # print(f"Chunk ID: {chunk_idx:02d}")
    spike_record_chunk = spike_record[chunk_idx]
    label_record_chunk = label_record[chunk_idx]

    output_layer_spikes = torch.stack(spike_record_chunk[-1])
    # print(output_layer_spikes.shape)
    # print(len(label_record_chunk))

    for sample_idx in range(0,len(label_record_chunk),constants.WINDOW_SLIDE):
        output_spike_record_window = output_layer_spikes[sample_idx]
        output_spike_record_window = output_spike_record_window.reshape(-1, output_spike_record_window.shape[-1])
        output_spike_record_window_cumsum = torch.cumsum(output_spike_record_window, dim=0)
        prediction_window = torch.argmax(output_spike_record_window_cumsum, dim=1, keepdim=True)
        prediction_window = prediction_window.squeeze(1).tolist()
        prediction_record_per_window.append(prediction_window)

        label = label_record_chunk[sample_idx]
        label_window = [int(label)]*(constants.WINDOW_SIZE*constants.TIME_STEPS_PER_SAMPLE)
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

chunk_average_accuracy_per_window = np.mean((prediction_record_per_window==label_record_per_window).astype(int), axis=0)
# print(chunk_average_accuracy_per_window)

# plt.figure(figsize=(10, 4))
# plt.plot(chunk_average_accuracy_per_window*100, marker='o', linestyle='-')
# plt.xlabel('Time Steps')
# plt.ylabel('Accuracy(%)')
# plt.ylim(50.0, 80.0)
# plt.title('Average Accuracy per Window Over Time')
# plt.grid(True)
# plt.tight_layout()

# save_path = os.path.join(save_dir, f"latency_plot_window_size_{constants.WINDOW_SIZE}.png")
# plt.savefig(save_path)
# plt.close()

# # print(chunk_average_accuracy_per_window)
# # print(chunk_average_accuracy_per_window.shape)
# print(f"Mean Accuracy Chunk: {np.mean(chunk_average_accuracy_per_window)}")


 

################################################################################################################################################################################################




# Test dataset setup
test_dataset = KFallDataset(dataset_path='/common/home/users/a/architm/Chunking_x_Streaming_SNNs/datasets/kfall_dataset/test', 
                           sampling_rate=constants.SAMPLING_RATE, 
                           window_size=constants.WINDOW_SIZE, 
                           window_slide=constants.WINDOW_SLIDE, 
                           windowing=False,
                           plotting=True)
test_loader = DataLoader(test_dataset, 
                        batch_size=constants.VAL_BATCH_SIZE, 
                        shuffle=False, 
                        drop_last=True)

checkpoint_path = f'/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/saves/stream_snn_model_lif682_win{constants.WINDOW_SIZE:02d}sample.pt'
# save_dir = f"/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/results/stream_snn_model_lif682_win{constants.WINDOW_SIZE:02d}sample"


# # Directory to save plots
# os.makedirs(save_dir, exist_ok=True)

snn_model = LIF_SNN(time_steps=constants.TIME_STEPS_PER_SAMPLE, v_reset=constants.V_RESET, bias=constants.BIAS, input_features=constants.INPUT_FEATURES)
snn_model = snn_model.to(device)
snn_model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
# print(snn_model)
# for p in snn_model.parameters():
#     print(p)


# Setup Spike Monitor
spike_seq_monitor = monitor.OutputMonitor(snn_model, neuron.ParametricLIFNode)

spike_record = []
label_record = []

total_spike_count = 0.0
# print(f'net={snn_model}')
snn_model.eval()
with torch.no_grad():

    for chunk_idx, (chunks, labels) in enumerate(test_loader):
    
        chunks = chunks.to(device=device)
        chunks = delta_encoding(chunks, delta_pos_prob=constants.DELTA_POS_PROB, delta_neg_prob=constants.DELTA_NEG_PROB)
        labels = labels.to(device=device)
        
        spike_record_chunk = []
        label_record_chunk = []

        for idx in range(len(chunks[0])):
            sample = chunks[:, idx, :]
            sample = rate(sample, num_steps=constants.TIME_STEPS_PER_SAMPLE)
            target = labels[:, idx]

            spk = snn_model(sample)

            label_record_chunk.append(target.item())

        label_record.append(label_record_chunk)
        spike_record.append([spike_seq_monitor['mlp.1'], spike_seq_monitor['mlp.3']])

        spike_seq_monitor.clear_recorded_data()
        functional.reset_net(snn_model)

spike_seq_monitor.remove_hooks()
del spike_seq_monitor


prediction_record_per_window = []
label_record_per_window = []

for chunk_idx in range(len(test_loader)):
    # print(f"Chunk ID: {chunk_idx:02d}")
    spike_record_chunk = spike_record[chunk_idx]
    label_record_chunk = label_record[chunk_idx]

    output_layer_spikes = torch.stack(spike_record_chunk[-1])

    for sample_idx in range(constants.WINDOW_SIZE-1,len(label_record_chunk),constants.WINDOW_SLIDE):
        output_spike_record_window = output_layer_spikes[sample_idx-constants.WINDOW_SIZE+1:sample_idx+1]
        output_spike_record_window = output_spike_record_window.reshape(-1, output_spike_record_window.shape[-1])
        output_spike_record_window_cumsum = torch.cumsum(output_spike_record_window, dim=0)
        prediction_window = torch.argmax(output_spike_record_window_cumsum, dim=1, keepdim=True)
        prediction_window = prediction_window.squeeze(1).tolist()
        prediction_record_per_window.append(prediction_window)

        label = label_record_chunk[sample_idx]
        label_window = [int(label)]*(constants.WINDOW_SIZE*constants.TIME_STEPS_PER_SAMPLE)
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

stream_average_accuracy_per_window = np.mean((prediction_record_per_window==label_record_per_window).astype(int), axis=0)
# print(stream_average_accuracy_per_window)

# average_accuracy_per_window_chunk = np.asarray([
#     0.64037048, 0.6312527, 0.64019028, 0.6382442, 0.64019028, 0.6402984,
#     0.64015425, 0.64044255, 0.6402984, 0.64044255, 0.64055067, 0.64062275,
#     0.64379415, 0.645524, 0.65294796, 0.65565086, 0.662318, 0.66527317,
#     0.66912931, 0.67442699, 0.67727404, 0.67950843, 0.68008505, 0.68314834,
#     0.68231945, 0.68534669, 0.68502234, 0.68570708, 0.68740089, 0.68981548,
#     0.69219403, 0.69255442, 0.69550959, 0.69641055, 0.69846475, 0.69929364,
#     0.69954591, 0.70098746, 0.70174427, 0.70293354, 0.70383451, 0.70646533,
#     0.70653741, 0.70761857, 0.70963673, 0.7103575, 0.71205132, 0.71190716,
#     0.71331267, 0.71334871, 0.71468214, 0.71561914, 0.71633992, 0.71691653,
#     0.71832204, 0.71997982, 0.72124117, 0.72181779, 0.7219259, 0.72383595,
#     0.72441257, 0.72542165, 0.72556581, 0.72816059, 0.72913363, 0.72895344,
#     0.73071933, 0.73064725, 0.73176445, 0.73216088, 0.73309788, 0.73425112,
#     0.73544039, 0.73558455, 0.73695401, 0.7389001, 0.73972899, 0.74034165,
#     0.74062996, 0.74196338, 0.74239585, 0.74383739, 0.74517082, 0.74553121,
#     0.74693672, 0.74679256, 0.74855845, 0.7488828, 0.74992792, 0.75028831,
#     0.7515857, 0.75227043, 0.75385613, 0.75327952, 0.75425256, 0.75500937,
#     0.75490125, 0.75511749, 0.75601845, 0.75688338
# ])


plt.figure(figsize=(10, 4))
plt.plot(chunk_average_accuracy_per_window*100, marker='o', linestyle='-', label="Streaming")
plt.plot(stream_average_accuracy_per_window*100, marker='o', linestyle='-', label="Chunking")
plt.xlabel('Time Steps')
plt.ylabel('Accuracy(%)')
plt.ylim(50.0, 80.0)
plt.title('Average Accuracy per Window Over Time')
plt.grid(True)
plt.legend()
plt.tight_layout()

save_path = os.path.join(save_dir, f"latency_plot_window_size_{constants.WINDOW_SIZE}.png")
plt.savefig(save_path)
plt.close()

# print(average_accuracy_per_window)
# print(average_accuracy_per_window.shape)
print(f"Mean Accuracy Chunk: {np.mean(chunk_average_accuracy_per_window)}")
print(f"Mean Accuracy Stream: {np.mean(stream_average_accuracy_per_window)}")



 