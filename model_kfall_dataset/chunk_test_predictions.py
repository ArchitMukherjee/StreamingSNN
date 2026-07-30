import constants
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
import torch
import os
from spikingjelly.clock_driven import functional
from utils import delta_encoding, rate
from utils import mse_count_loss, accuracy_rate
from torch.utils.data import DataLoader
from dataloader import KFallDataset
from models import LIF_SNN


# Device setup
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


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

# val_dataset_weights = torch.tensor([0.6597, 2.0654], device=device)
# val_loss_function = mse_count_loss(correct_rate=0.7, incorrect_rate=0.3, weight=val_dataset_weights)

checkpoint_path = f'/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/saves/chunk_snn_model_lif682_win{constants.WINDOW_SIZE:02d}samples.pt'
save_dir = f"/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/results/chunk_snn_model_lif682_win{constants.WINDOW_SIZE:02d}samples"

# Directory to save plots
os.makedirs(save_dir, exist_ok=True)

snn_model = LIF_SNN(time_steps=constants.TIME_STEPS_PER_SAMPLE, v_reset=constants.V_RESET, bias=constants.BIAS, input_features=constants.INPUT_FEATURES)
snn_model = snn_model.to(device)
snn_model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
print(snn_model)
for p in snn_model.parameters():
    print(p)

snn_model.eval()
chunk_predictions = {}
chunk_labels = {}

with torch.no_grad():
    val_loss_sum = 0.0
    val_acc_sum = 0.0

    for _, (window, target, chunk_idx, _) in enumerate(test_loader):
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

        # loss = mse_count_loss(spk_out=spike_memory, targets=target, weight=train_dataset_weights)
        # val_loss_sum += loss.item()

        # acc = accuracy_rate(spike_memory, target)
        # val_acc_sum += acc

        functional.reset_net(snn_model)

        # Process and store predictions for plotting
        chunk_id = chunk_idx.item()
        pred_spike_sum = torch.sum(spike_memory[:, 0, :], dim=0).cpu().numpy()
        predicted_label = int(np.argmax(pred_spike_sum))
        true_label = target.item()

        if chunk_id not in chunk_predictions:
            chunk_predictions[chunk_id] = []
            chunk_labels[chunk_id] = []

        chunk_predictions[chunk_id].append(predicted_label)
        chunk_labels[chunk_id].append(true_label)

    # Plotting per chunk
    for chunk_id in chunk_predictions:
        preds = chunk_predictions[chunk_id]
        labels = chunk_labels[chunk_id]
        x = np.arange(len(preds))
        colors = ['red' if p == 1 else 'blue' for p in preds]

        fig, ax = plt.subplots(figsize=(30, 5))

        ax.scatter(x, preds, color=colors, marker='o', label='Predicted Label')

        for i, label in enumerate(labels):
            ax.axvspan(i - 0.5, i + 0.5, color='lightcoral' if label == 1 else 'lightblue', alpha=0.3)

        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=10, label='Prediction: 0'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='Prediction: 1'),
            Line2D([0], [0], color='lightblue', lw=4, label='Actual Label: 0'),
            Line2D([0], [0], color='lightcoral', lw=4, label='Actual Label: 1')
        ]
        ax.legend(handles=legend_elements, loc='lower right')
        ax.set_xlabel("Sample")
        ax.set_ylabel("Predicted Label")
        ax.set_title(f"Predictions for Chunk {chunk_id}, Memory Size: {constants.WINDOW_SIZE}")

        save_path = os.path.join(save_dir, f"predictions_chunk_{chunk_id}_memory{constants.WINDOW_SIZE}.png")
        plt.savefig(save_path)
        plt.close()
