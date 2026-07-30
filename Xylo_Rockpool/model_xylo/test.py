import torch
from torch.utils.data import DataLoader
from snntorch import functional as SF
from rockpool.nn.modules import LinearTorch, LIFTorch
from rockpool.nn.combinators import Sequential
from rockpool.parameters import Constant

from dataloader import SUTDDataset
from utils import gaussian_temporal_encoding

# -------------------------------
# Model definition
# -------------------------------
def SimpleNet(Nin, Nhidden, Nout):
    neuron_parameters = {
        'tau_syn': Constant(2e-3),
        'tau_mem': Constant(20e-3),
        'threshold': Constant(1.),
        'dt': 1e-3,
    }
    return Sequential(
        LinearTorch((Nin, Nin)),
        LIFTorch(Nin, **neuron_parameters),

        LinearTorch((Nin, Nhidden)),
        LIFTorch(Nhidden, **neuron_parameters),

        LinearTorch((Nhidden, Nout)),
        LIFTorch(Nout, **neuron_parameters)
    )

# -------------------------------
# Device
# -------------------------------
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print("Using device:", device)

# -------------------------------
# Dataset
# -------------------------------
sampling_rate = 100

test_dataset = SUTDDataset(
    '/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/test',
    sampling_rate=sampling_rate
)
print(len(test_dataset))
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, drop_last=True)

# -------------------------------
# Model Init + Load Checkpoint
# -------------------------------
Nin = 16
Nhidden = 4
Nout = 2

net = SimpleNet(Nin, Nhidden, Nout).to(device)
# checkpoint_name = f'xylo_model_learnable_Tmem_{Nin}-{Nhidden}-{Nout}_batch_size4_lrscheduler_Tsyn_fixed'
# checkpoint_name = f'xylo_model_{Nin}-{Nhidden}-{Nout}_Tsyn2e-3_Tmem2e-3'
checkpoint_name = f'xylo_model_sr{sampling_rate}'
checkpoint_path = f'/Users/archit/Documents/Projects/Xylo_Rockpool/model_xylo/saves/{checkpoint_name}.pt'

net.load_state_dict(torch.load(checkpoint_path, map_location=device))
net.eval()
net = net.reset_state()

print(f"Loaded checkpoint: {checkpoint_path}")

# -------------------------------
# Loss function
# -------------------------------
loss_fn = SF.mse_count_loss(correct_rate=0.2, incorrect_rate=0.03)

# -------------------------------
# Evaluation Loop
# -------------------------------
test_loss_sum, test_acc_sum, n_batches_test = 0, 0, 0

with torch.no_grad():
    for sample, target in test_loader:
        sample = sample.to(device=device, dtype=torch.float32)
        target = target.to(device=device)

        # Gaussian Temporal Encoding
        _, input = gaussian_temporal_encoding(sample, ymin=0, ymax=1, m=8,
                                              gamma=0.7, t1=0, t2=127, p_thresh=0.5)
        input = torch.permute(torch.flatten(input, start_dim=1, end_dim=-2), (0, 2, 1))

        # Forward pass
        output, _, _ = net(input)
        output = torch.permute(output, (1, 0, 2))

        # Metrics
        acc = SF.accuracy_rate(output, target)
        loss = loss_fn(output, target)

        test_acc_sum += acc
        test_loss_sum += loss.item()
        n_batches_test += 1

        net = net.reset_state()

# -------------------------------
# Final Results
# -------------------------------
avg_test_acc = test_acc_sum / n_batches_test
avg_test_loss = test_loss_sum / n_batches_test

print(f"Test Loss: {avg_test_loss:.4f}")
print(f"Test Accuracy: {avg_test_acc:.4f}")
