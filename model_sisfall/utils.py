import torch.nn as nn
import torch
import numpy as np
import snntorch.functional as SF


### ENCODING FUNCTIONS ###

# def lc_sampling(sensor_values, n_levels=10):
#     """
#     Performs level crossing sampling on normalized sensor values, returning separate spikes for increases and decreases.
    
#     Args:
#         sensor_values: A NumPy array of shape [batch_size, number_of_channels, sequence_length].
#         n_levels: The number of levels to use for sampling.
        
#     Returns:
#         A tuple of two NumPy arrays:
#         - The first array contains spikes when the sensor value increases at a level crossing (shape: [batch_size, number_of_channels, sequence_length]).
#         - The second array contains spikes when the sensor value decreases at a level crossing (shape: [batch_size, number_of_channels, sequence_length]).
#     """
#     batch_size, num_channels, seq_len = sensor_values.shape
#     # print(f"Input shape: {sensor_values.shape}")

#     # Calculate level spacing
#     level_spacing = 1.0 / n_levels

#     # Create a list of levels
#     levels = np.linspace(level_spacing, 1.0, n_levels)

#     # Initialize spikes arrays
#     spikes_up = torch.zeros((batch_size, num_channels, seq_len), dtype=torch.float32)
#     spikes_down = torch.zeros((batch_size, num_channels, seq_len), dtype=torch.float32)

#     # Iterate through each batch and channel
#     for batch in range(batch_size):
#         for channel in range(num_channels):
#             # Iterate through the sensor values
#             for i in range(1, seq_len):
#                 # Check if the previous value was below a level and the current value is above (for spikes_up)
#                 for level in levels:
#                     if sensor_values[batch, channel, i - 1] < level and sensor_values[batch, channel, i] >= level:
#                         spikes_up[batch, channel, i] = 1.0
#                         break

#                 # Check if the previous value was above a level and the current value is below (for spikes_down)
#                 for level in levels:
#                     if sensor_values[batch, channel, i - 1] > level and sensor_values[batch, channel, i] <= level:
#                         spikes_down[batch, channel, i] = 1.0
#                         break
#     # spikes_up = torch.tensor(spikes_up, dtype=torch.float)
#     # spikes_down = torch.tensor(spikes_down, dtype=torch.float)
#     return spikes_up, spikes_down

# def lc_sampling(sensor_values, n_levels=10):
#     B, T, N = sensor_values.shape
#     level_spacing = 1.0/n_levels
#     levels = np.linspace(level_spacing, 1.0, n_levels)

#     spikes_up = torch.zeros((T, B, N), dtype=torch.float32)
#     spikes_down = torch.zeros((T, B, N), dtype=torch.float32)

#     for batch in range(B):
#         for channel in range(N):
#             # Iterate through the sensor values
#             for i in range(1, T):
#                 # Check if the previous value was below a level and the current value is above (for spikes_up)
#                 for level in levels:
#                     if sensor_values[batch, i - 1, channel] < level and sensor_values[batch, i, channel] >= level:
#                         spikes_up[batch, i, channel] = 1.0
#                         break

#                 # Check if the previous value was above a level and the current value is below (for spikes_down)
#                 for level in levels:
#                     if sensor_values[batch, i - 1, channel] > level and sensor_values[batch, i, channel] <= level:
#                         spikes_down[batch, i, channel] = 1.0
#                         break
    
#     return spikes_up, spikes_down


def lc_sampling_fast(sensor_values: torch.Tensor, n_levels: int = 10):
    """
    Fast approximation using quantized level bins.
    sensor_values: (B, T, N) in [0,1]
    returns: (T, B, N)
    """
    B, T, N = sensor_values.shape
    device = sensor_values.device

    prev = sensor_values[:, :-1, :]
    curr = sensor_values[:,  1:, :]

    # Bin index in [0..n_levels] (clamp protects 1.0 edge)
    prev_bin = torch.floor(torch.clamp(prev, 0, 1) * n_levels).to(torch.int32)
    curr_bin = torch.floor(torch.clamp(curr, 0, 1) * n_levels).to(torch.int32)

    cross_up_any = curr_bin > prev_bin
    cross_down_any = curr_bin < prev_bin

    spikes_up = torch.zeros((T, B, N), device=device, dtype=torch.float32)
    spikes_down = torch.zeros((T, B, N), device=device, dtype=torch.float32)
    spikes_up[1:] = cross_up_any.permute(1, 0, 2).float()
    spikes_down[1:] = cross_down_any.permute(1, 0, 2).float()
    return spikes_up, spikes_down


### LOSS FUNCTIONS ###
loss_fn = SF.mse_count_loss(correct_rate=0.7, incorrect_rate=0.3)

def streaming_mse_count_loss(spk_out, targets, memory):
    # print(spk_out.shape)
    # print(targets.shape)
    window_count = 0
    T,B,C = spk_out.shape
    loss_sum = 0

    for i in range(0, T-memory+1):
        window_count += 1
        if i < memory:
            window = spk_out[:i]
        else:
            window = spk_out[i-memory:i]
        
        loss = loss_fn(spk_out=window, targets=targets[:,i])
        loss_sum += loss

    avg_loss = loss_sum/window_count
    # print(f'window_count:{window_count}')

    return avg_loss


### ACCURACY FUNCTIONS ###

def streaming_accuracy(spk_out, targets, memory):
    T, B, C = spk_out.shape
    correct = 0
    total = 0

    for i in range(T):
        if i < memory:
            window = spk_out[:i+1]          # [T, B, C]
        else:
            window = spk_out[i-memory+1:i+1]

        spike_count = window.sum(dim=0)     # [B, C]
        pred = spike_count.argmax(dim=1)    # [B]
        label = targets[:, i]               # [B]

        correct += (pred == label).sum().item()
        total += B
    
    acc = correct / total

    return acc
