from dataloader import SUTDDataset
from utils import gaussian_temporal_encoding, mse_count_loss
import torch
from torch.optim import Adam
import torch.optim.lr_scheduler as lr_scheduler
from torch.nn import CrossEntropyLoss
from torch.utils.data import Dataset, DataLoader
from snntorch import functional as SF
import tqdm
from rockpool.nn.modules import LinearTorch, LIFTorch
from rockpool.nn.combinators import Sequential
from rockpool.parameters import Constant
import rockpool.transform.torch_transform as tt
import rockpool.utilities.tree_utils as tu
from rockpool.training.torch_loss import make_bounds, bounds_cost
import os
from torch.utils.tensorboard import SummaryWriter
import sys

import warnings
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=".*torch.nn.utils.stateless.functional_call.*"
)

torch.manual_seed(0)

def SimpleNet(Nin, Nhidden, Nout):
    neuron_parameters = {
        'tau_syn': Constant(2e-3),
        'tau_mem': Constant(20e-3),
        'threshold': Constant(1.),
        'dt': 1e-3,                    #1 ms
    }
    return Sequential(
        LinearTorch((Nin, Nin)),
        LIFTorch(Nin, **neuron_parameters),

        LinearTorch((Nin, Nhidden)),
        LIFTorch(Nhidden, **neuron_parameters),

        LinearTorch((Nhidden, Nout)),
        LIFTorch(Nout, **neuron_parameters)
    )




device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print("Using device:", device)

sampling_rate = 100

train_dataset = SUTDDataset(
    '/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/train',
    sampling_rate=sampling_rate
)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, drop_last=True)

test_dataset = SUTDDataset(
    '/Users/archit/Documents/Projects/SUTD_Dataset_Cleaning/activity_02_dataset_filtered/train_test_splits/window_128_step8/processed_dataset_activity_02_smoothened_zscore/test',
    sampling_rate=sampling_rate
)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, drop_last=True)

Nin = 16
Nhidden = 4
Nout = 2

net = SimpleNet(Nin, Nhidden, Nout).to(device)

print(net)
print(net.parameters())
print(net.simulation_parameters())
# sys.exit(0)
############ QUANTIZATION TRANSFORM #################

tconfig = tt.make_param_T_config(net, lambda p: tt.int_quant(p, n_bits=8), "weights")
tconfig = tu.tree_update(tconfig, tt.make_param_T_config(net, lambda p: tt.int_quant(p, n_bits=8), "bias"))
print(tconfig)

tnet = tt.make_param_T_network(net, tconfig)

print(tnet)



# sys.exit(0)
#####################################################

checkpoint_name = f'xylo_model_{Nin}-{Nhidden}-{Nout}_Tsyn2e-3_Tmem20e-3_qa_training'
checkpoint_path = f'/Users/archit/Documents/Projects/Xylo_Rockpool/model_xylo/saves/{checkpoint_name}.pt'

log_dir = os.path.join("/Users/archit/Documents/Projects/Xylo_Rockpool/model_xylo/logs", checkpoint_name)
os.makedirs(log_dir, exist_ok=True)
writer = SummaryWriter(log_dir=log_dir)

# - Optimiser
optimizer = Adam(tnet.parameters().astorch(), lr=1e-3)
scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
# - Loss function
# loss_fn = SF.ce_count_loss()
loss_fn = SF.mse_count_loss(correct_rate=0.2, incorrect_rate=0.03)
# lb, ub = make_bounds(tnet.parameters())
# lb = tu.set_matching(lb, tnet.parameters('taus'), 0.)
# print(bounds_cost(tnet.parameters(), lb, ub))
# - Record loss values
loss_t = []
num_epochs = 100

best_test_acc = 0.0

# - Training and testing loop
with tqdm.trange(num_epochs) as pbar:

    for epoch in pbar:
        tnet.train()
        train_loss_sum, train_acc_sum, n_batches_train = 0, 0, 0
        for sample, target in train_loader:
            sample = sample.to(device=device, dtype=torch.float32)
            target = target.to(device=device)

            # --- Gaussian Temporal Encoding ---
            _, input = gaussian_temporal_encoding(sample, ymin=0, ymax=1, m=8, gamma=0.7, t1=0, t2=127, p_thresh=0.5)
            input = torch.permute(torch.flatten(input, start_dim=1, end_dim=-2), (0, 2, 1))

            # print(input.shape)
            # print(input[0,:,:])
            output, _, _ = tnet(input)
            output = torch.permute(output, (1, 0, 2))

            # print(output.shape)
            # print(output[:,0,:])

            acc = SF.accuracy_rate(output, target)
            train_acc_sum += acc

            # loss = mse_count_loss(output, target)
            # print(loss)
            # sys.exit(0)
            loss = loss_fn(output, target) 
            # + bounds_cost(tnet.parameters(), lb, ub)
            train_loss_sum += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_t.append(loss.item())
            n_batches_train += 1

            # print(tnet.parameters("taus"))
            # print("===")
            # print(type(tnet.parameters()))


        # --- Compute train averages ---
        avg_train_acc = train_acc_sum / n_batches_train
        avg_train_loss = train_loss_sum / n_batches_train

        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Accuracy/Train", avg_train_acc, epoch)

        # --- TEST LOOP ---
        tnet.eval()
        test_loss_sum, test_acc_sum, n_batches_test = 0, 0, 0
        tnet = tnet.reset_state()
        with torch.no_grad():
            for sample, target in test_loader:
                sample = sample.to(device=device, dtype=torch.float32)
                target = target.to(device=device)

                _, input = gaussian_temporal_encoding(sample, ymin=0, ymax=1, m=8, gamma=0.7, t1=0, t2=127, p_thresh=0.5)
                input = torch.permute(torch.flatten(input, start_dim=1, end_dim=-2), (0, 2, 1))

                output, _, _ = tnet(input)
                output = torch.permute(output, (1, 0, 2))

                acc = SF.accuracy_rate(output, target)
                test_acc_sum += acc

                loss = loss_fn(output, target) 
                # + bounds_cost(tnet.parameters(), lb, ub)
                test_loss_sum += loss.item()
                n_batches_test += 1

                # tnet = tnet.reset_state()

        avg_test_acc = test_acc_sum / n_batches_test
        avg_test_loss = test_loss_sum / n_batches_test

        writer.add_scalar("Loss/Test", avg_test_loss, epoch)
        writer.add_scalar("Accuracy/Test", avg_test_acc, epoch)

        scheduler.step(avg_test_loss)

        # --- Save checkpoint only if accuracy improves ---
        if avg_test_acc > best_test_acc:
            best_test_acc = avg_test_acc
            # torch.save({
            #     'epoch': epoch,
            #     'model_state_dict': tnet.state_dict(),
            #     'optimizer_state_dict': optimizer.state_dict(),
            #     'scheduler_state_dict': scheduler.state_dict(),
            #     'test_acc': avg_test_acc,
            #     'test_loss': avg_test_loss
            # }, checkpoint_path)
            ttnet = tt.apply_T(tnet, inplace=True)
            unpatched_net = tt.remove_T_net(ttnet, inplace=True)
            torch.save(unpatched_net.state_dict(), checkpoint_path)
            pbar.write(f"✅ Saved new best model with acc {avg_test_acc:.4f}")


        # --- Update progress bar with metrics ---
        pbar.set_postfix({
            "Train Loss": f"{avg_train_loss:.4f}",
            "Train Acc": f"{avg_train_acc:.4f}",
            "Test Loss": f"{avg_test_loss:.4f}",
            "Test Acc": f"{avg_test_acc:.4f}"
        })
    
        # torch.save(tnet.state_dict(), checkpoint_path)

writer.close()
