import torch.nn as nn
import torch
import numpy as np

def delta(
    data,
    threshold=0.1,
    padding=False,
    off_spike=False,
):
    """Generate spike only when the difference between two subsequent
    time steps meets a threshold.
    Optionally include off_spikes for negative changes.

    Example::

        a = torch.Tensor([1, 2, 2.9, 3, 3.9])
        spikegen.delta(a, threshold=1)
        >>> tensor([1., 1., 0., 0., 0.])

        spikegen.delta(a, threshold=1, padding=True)
        >>> tensor([0., 1., 0., 0., 0.])

        b = torch.Tensor([1, 2, 0, 2, 2.9])
        spikegen.delta(b, threshold=1, off_spike=True)
        >>> tensor([ 1.,  1., -1.,  1.,  0.])

        spikegen.delta(b, threshold=1, padding=True, off_spike=True)
        >>> tensor([ 0.,  1., -1.,  1.,  0.])

    :param data: Data tensor for a single batch of shape [num_steps x batch
        x input_size]
    :type data: torch.Tensor

    :param threshold: Input features with a change greater than the thresold
        across one timestep will generate a spike, defaults to ``0.1``
    :type thr: float, optional

    :param padding: Used to change how the first time step of spikes are
        measured. If ``True``, the first time step will be repeated with itself
        resulting in ``0``'s for the output spikes.
        If ``False``, the first time step will be padded with ``0``'s, defaults
        to ``False``
    :type padding: bool, optional

    :param off_spike: If ``True``, negative spikes for changes less than
        ``-threshold``, defaults to ``False``
    :type off_spike: bool, optional

    """

    if padding:
        data_offset = torch.cat((data[0].unsqueeze(0), data))[
            :-1
        ]  # duplicate first time step, remove final step
    else:
        data_offset = torch.cat(
            (torch.zeros_like(data[0]).unsqueeze(0), data)
        )[
            :-1
        ]  # add 0's to first step, remove final step

    if not off_spike:
        return torch.ones_like(data) * ((data - data_offset) >= threshold)

    else:
        on_spk = torch.ones_like(data) * ((data - data_offset) >= threshold)
        off_spk = -torch.ones_like(data) * ((data - data_offset) <= -threshold)
        return on_spk + off_spk

def delta_encoding(data, delta_pos_prob=0.7, delta_neg_prob=0.01):
    batch_size, num_steps, num_channels = data.shape
    output = torch.zeros(batch_size, num_steps, 2 * num_channels, device=data.device) 
    for batch in range(batch_size):
        for channel in range(num_channels):
            # print(data[batch, :, ])
            output[batch,:,2*channel] = delta(data[batch,:,channel],threshold = 0.005, padding=True, off_spike=True) # threshold was 0.008
            output[batch,:, 2*channel][output[batch,:, 2*channel]==-1]=0
            output[batch,:,2*channel+1] = delta(data[batch,:,channel],threshold = 0.005, padding=True, off_spike=True) # threshold was 0.008
            output[batch,:, 2*channel+1][output[batch,:, 2*channel+1]==1]=0
            output[batch,:, 2*channel+1][output[batch,:, 2*channel+1]==-1]=1
    
    output[output==0]=delta_neg_prob
    output[output==1]=delta_pos_prob
    
    return output



def rate(input, num_steps):
    """
    Generate Poisson spike trains using input rates (0-1).

    Args:
        input: Tensor of shape (batch_size, num_outputs), values ∈ [0,1]
        num_steps: int, number of timesteps to simulate

    Returns:
        spikes: Tensor of shape (num_steps, batch_size, num_outputs) with 0s and 1s
    """
    # Expand input to (num_steps, batch_size, num_outputs)
    input = input.unsqueeze(0).expand(num_steps, -1, -1)

    # Generate uniform random values on the same device and dtype
    rand = torch.rand_like(input)

    # Spike if input rate > random threshold
    spikes = (rand < input).float()

    return spikes




def mse_count_loss(spk_out, targets, weight):
    num_steps, batch_size, num_outputs = spk_out.shape
    correct_rate = 0.7
    incorrect_rate = 0.3

    loss_fn = nn.MSELoss(reduction='none')

    spike_count = torch.sum(spk_out, 0)
    # print(spike_count)
    # print(targets)

    spike_count_target = nn.functional.one_hot(targets.long(), num_classes=num_outputs).float()
    spike_count_target[spike_count_target==0.0] = incorrect_rate*num_steps
    spike_count_target[spike_count_target==1.0] = correct_rate*num_steps
    # print(spike_count)
    # print(spike_count_target)

    loss = loss_fn(spike_count, spike_count_target)
    # print(loss)
    # print(loss.shape)

    loss = torch.mean(loss[:]*weight)
    # print(loss)

    return loss

def accuracy_rate(spk_out, targets):

    _, idx = spk_out.sum(dim=0).max(1)
    accuracy = np.mean((targets == idx).detach().cpu().numpy())

    return accuracy



# Calculate class weights based on actual label distribution in datasets
def calculate_class_weights(dataset, is_window=True):
    num_0 = 0
    num_1 = 0
    
    for _, labels in dataset:
        if is_window:
            # Train dataset returns single label
            if labels == 0:
                num_0 += 1
            else:
                num_1 += 1
                
        else:
            # Test dataset returns array of labels
            for label in labels:
                if label == 0:
                    num_0 += 1
                else:
                    num_1 += 1
    return num_0, num_1


import torch

def lc_sampling(x: torch.Tensor, num_thresholds: int) -> torch.Tensor:
    """
    Perform level crossing sampling on an input tensor.

    Args:
        x (torch.Tensor): Input tensor of shape [batch_size, num_steps, input_dim],
                          with values normalized to [0, 1].
        num_thresholds (int): Number of equally spaced thresholds in the range (0, 1).

    Returns:
        torch.Tensor: Output tensor of shape [batch_size, num_steps, 2 * input_dim],
                      where the last dimension encodes positive and negative crossings.
    """
    batch_size, num_steps, input_dim = x.shape

    # Compute equally spaced thresholds in the range (0, 1)
    levels = torch.linspace(0, 1, num_thresholds, device=x.device)[1:-1]

    # Expand x to [batch_size, num_steps, input_dim, num_thresholds]
    x_prev = x[:, :-1].unsqueeze(-1)
    x_next = x[:, 1:].unsqueeze(-1)
    levels = levels.view(1, 1, 1, -1)  # Shape [1, 1, 1, num_thresholds]

    # Detect positive crossing: prev < level and next >= level
    pos_cross = (x_prev < levels) & (x_next >= levels)

    # Detect negative crossing: prev >= level and next < level
    neg_cross = (x_prev >= levels) & (x_next < levels)

    # Any crossing per threshold
    pos_cross_any = pos_cross.any(dim=-1).float()  # [batch, num_steps - 1, input_dim]
    neg_cross_any = neg_cross.any(dim=-1).float()

    # Pad the first step with zeros to maintain original time dimension
    zero_pad = torch.zeros((batch_size, 1, input_dim), device=x.device)

    pos_cross_padded = torch.cat([zero_pad, pos_cross_any], dim=1)
    neg_cross_padded = torch.cat([zero_pad, neg_cross_any], dim=1)

    # Concatenate crossings along the last dimension
    lc_features = torch.cat([pos_cross_padded, neg_cross_padded], dim=-1)  # [batch, steps, 2 * input_dim]

    return lc_features
