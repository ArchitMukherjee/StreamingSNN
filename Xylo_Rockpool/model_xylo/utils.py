import numpy as np
import torch
import torch.nn.functional as F

def gaussian_temporal_encoding(signal, ymin=None, ymax=None, m=10, gamma=0.5, 
                              t1=0.0, t2=1000.0, p_thresh=0.5, return_torch=None):
    """
    Gaussian Temporal Encoding for single or batched multi-channel time series.
    Compatible with both NumPy arrays and PyTorch tensors.

    Args:
        signal (np.ndarray or torch.Tensor): Time series data with shape:
                           - 1D: [T] for single time series
                           - 3D: [batch_size, T, num_channels] for batched multi-channel
        ymin (float, np.ndarray, torch.Tensor, or None): Minimum bound.
        ymax (float, np.ndarray, torch.Tensor, or None): Maximum bound.
        m (int): Number of encoding neurons per channel.
        gamma (float): Scaling for Gaussian width.
        t1, t2 (float): Start and end time of encoded spike trains.
        p_thresh (float): Probability threshold for spiking.
        return_torch (bool or None): If True, return torch tensors. If None, auto-detect from input.

    Returns:
        spike_times (list): Spike times structure depends on input dimensionality.
        spike_trains (np.ndarray or torch.Tensor): Binary spike train matrix.
    """
    # Detect input type and import torch if needed
    is_torch_input = False
    torch = None
    
    if hasattr(signal, 'detach'):  # Duck typing for torch tensor
        is_torch_input = True
        try:
            import torch as torch_module
            torch = torch_module
        except ImportError:
            raise ImportError("PyTorch is required to process torch.Tensor inputs")
    
    # Determine return type
    if return_torch is None:
        return_torch = is_torch_input
    elif return_torch and torch is None:
        try:
            import torch as torch_module
            torch = torch_module
        except ImportError:
            raise ImportError("PyTorch is required when return_torch=True")
    
    # Convert inputs to numpy for processing
    if is_torch_input:
        device = signal.device
        dtype = signal.dtype
        signal_np = signal.detach().cpu().numpy()
        
        # Convert bounds if they are torch tensors
        if ymin is not None and hasattr(ymin, 'detach'):
            ymin = ymin.detach().cpu().numpy()
        if ymax is not None and hasattr(ymax, 'detach'):
            ymax = ymax.detach().cpu().numpy()
    else:
        signal_np = np.asarray(signal)
    
    # Normalize input to 3D [batch_size, T, num_channels]
    original_shape = signal_np.shape
    if signal_np.ndim == 1:
        signal_np = signal_np[None, :, None]  # [1, T, 1]
        is_1d_input = True
    elif signal_np.ndim == 3:
        is_1d_input = False
    else:
        raise ValueError(f"Input must be 1D [T] or 3D [batch_size, T, num_channels], got shape {original_shape}")
    
    batch_size, T, num_channels = signal_np.shape
    
    # Vectorized bounds computation
    if ymin is None:
        ymin = np.min(signal_np, axis=(0, 1))  # [num_channels]
    else:
        ymin = np.broadcast_to(np.atleast_1d(ymin), (num_channels,))
        
    if ymax is None:
        ymax = np.max(signal_np, axis=(0, 1))  # [num_channels]
    else:
        ymax = np.broadcast_to(np.atleast_1d(ymax), (num_channels,))
    
    # Vectorized center and sigma computation
    y_range = ymax - ymin
    y_range = np.where(y_range == 0, 1e-6, y_range)  # Avoid division by zero
    
    # Compute centers for all channels: [num_channels, m]
    i_vals = np.arange(1, m + 1)  # [m]
    mu = ymin[:, None] + (i_vals - 1) * y_range[:, None] / (m - 2)  # [num_channels, m]
    sigma = gamma * y_range / (m - 2)  # [num_channels]
    
    # Initialize outputs with appropriate dtype
    spike_trains = np.zeros((batch_size, num_channels, m, T), dtype=np.float32)
    spike_times = [[[] for _ in range(num_channels)] for _ in range(batch_size)]
    
    # Pre-compute simulation time
    sim_time = np.linspace(t1, t2, T)
    dt = (t2 - t1) / T
    
    # Process all data vectorized where possible
    for b in range(batch_size):
        for c in range(num_channels):
            # Initialize spike times for this batch-channel
            spike_times[b][c] = [[] for _ in range(m)]
            
            # Get channel data and parameters
            y_data = signal_np[b, :, c]  # [T]
            mu_c = mu[c]  # [m]
            sigma_c = sigma[c]  # scalar
            
            # Vectorized Gaussian computation across time and neurons
            y_expanded = y_data[:, None]  # [T, 1]
            mu_expanded = mu_c[None, :]   # [1, m]
            
            # Compute probabilities: [T, m]
            prob_proj = np.exp(-0.5 * ((y_expanded - mu_expanded) / sigma_c) ** 2)
            
            # Find spikes: [T, m] boolean mask
            spike_mask = prob_proj >= p_thresh
            
            # Get spike indices
            t_indices, neuron_indices = np.where(spike_mask)
            
            # Compute spike times vectorized
            if len(t_indices) > 0:
                # Get probabilities for spiking neurons
                spike_probs = prob_proj[t_indices, neuron_indices]
                
                # Compute delays
                delay_ratios = 1 - (spike_probs - p_thresh) / (1 - p_thresh + 1e-12)
                delay_ratios = np.clip(delay_ratios, 0, 1)
                
                # Compute effective spike times
                effective_spike_times = sim_time[t_indices] + delay_ratios * dt
                
                # Assign to spike_trains
                spike_trains[b, c, neuron_indices, t_indices] = 1
                
                # Group by neuron for spike_times
                for i, (t_idx, neuron_idx) in enumerate(zip(t_indices, neuron_indices)):
                    spike_times[b][c][neuron_idx].append(effective_spike_times[i])
    
    # Convert output to torch if requested
    if return_torch:
        # Ensure compatible dtype for the target device
        if is_torch_input:
            target_device = device
            # Use float32 for MPS and other backends that don't support float64
            if target_device.type == 'mps' or spike_trains.dtype == np.float64:
                spike_trains = spike_trains.astype(np.float32)
        else:
            target_device = 'cpu'
            # Default to float32 to avoid dtype issues
            spike_trains = spike_trains.astype(np.float32)
        
        if is_1d_input:
            spike_trains_out = torch.from_numpy(spike_trains[0, 0]).to(target_device)
        else:
            spike_trains_out = torch.from_numpy(spike_trains).to(target_device)
    else:
        if is_1d_input:
            spike_trains_out = spike_trains[0, 0]
        else:
            spike_trains_out = spike_trains
    
    # Return in original format
    if is_1d_input:
        spike_times_out = spike_times[0][0]  # Extract single batch, single channel
        return spike_times_out, spike_trains_out
    else:
        return spike_times, spike_trains_out
    




# def mse_count_loss(spk_out, labels, correct_rate=0.2, incorrect_rate=0.03):
#     # print(spk_out.shape)
#     # print(labels.shape)

#     time_steps, batch_size, num_class = spk_out.shape

#     max_spikes_per_ts = 65536
#     max_spikes = max_spikes_per_ts*time_steps

#     correct_spike_count = max_spikes * correct_rate
#     incorrect_spike_count = max_spikes * incorrect_rate

#     spk_sum = torch.sum(spk_out, dim=0)
#     pred = torch.argmax(spk_sum, dim=1)

#     target = F.one_hot(labels)
#     target[target==0] = incorrect_spike_count
#     target[target==1] = correct_spike_count

#     # print(spk_sum.shape)

#     # print(target)
#     # print(correct_spike_count)
#     # print(incorrect_spike_count)tar


#     return 0

import torch
import torch.nn.functional as F

def mse_count_loss(spk_out, labels, correct_rate=0.2, incorrect_rate=0.03):
    """
    MSE loss between spike counts and expected target spike counts.

    Args:
        spk_out: Tensor [time_steps, batch_size, num_class], binary spikes.
        labels: Tensor [batch_size], ground truth class indices.
        correct_rate: Fraction of max spikes to assign to correct class.
        incorrect_rate: Fraction of max spikes to assign to incorrect classes.
    """
    time_steps, batch_size, num_class = spk_out.shape

    max_spikes_per_ts = 65536
    max_spikes = max_spikes_per_ts * time_steps

    correct_spike_count = max_spikes * correct_rate
    incorrect_spike_count = max_spikes * incorrect_rate

    # Sum spikes over time
    spk_sum = torch.sum(spk_out, dim=0)  # [batch_size, num_class]

    # Build target matrix
    target = F.one_hot(labels, num_classes=num_class).float()
    target = target * correct_spike_count + (1 - target) * incorrect_spike_count

    # MSE loss
    loss = F.mse_loss(spk_sum, target)

    return loss