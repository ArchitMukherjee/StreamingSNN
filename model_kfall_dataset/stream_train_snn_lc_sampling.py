import constants
import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.tensorboard import SummaryWriter
from spikingjelly.activation_based import functional
from dataloader import KFallDataset
from models import LIF_SNN
from utils import mse_count_loss, accuracy_rate, delta_encoding, rate, calculate_class_weights, lc_sampling

torch.manual_seed(0) 

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(device)


# # Training and Testing Class weights
# train_dataset_weights = torch.ones(2,dtype=torch.float, device=device)
# val_dataset_weights = torch.ones(2,dtype=torch.float, device=device)

# train_num_1 = 36885
# train_num_0 = 65715
# val_num_1 = 9976
# val_num_0 = 18024

# train_dataset_weights[0] = (train_num_0+train_num_1)/(2*train_num_0)
# train_dataset_weights[1] = (train_num_0+train_num_1)/(2*train_num_1)

# val_dataset_weights[0] = (val_num_0+val_num_1)/(2*val_num_0)
# val_dataset_weights[1] = (val_num_0+val_num_1)/(2*val_num_1)

# print(f"Training Loss Weights: {train_dataset_weights}")
# print(f"Validation Loss Weights: {val_dataset_weights}")


# train_dataset = KFallDataset(dataset_path='/common/home/users/a/architm/Chunking_x_Streaming_SNNs/datasets/kfall_dataset/train', sampling_rate=constants.SAMPLING_RATE, window_size=constants.WINDOW_SIZE, window_slide=constants.WINDOW_SLIDE, windowing=True)
# train_loader = DataLoader(train_dataset, batch_size=constants.TRAIN_BATCH_SIZE, shuffle=True, drop_last=True)

# test_dataset = KFallDataset(dataset_path='/common/home/users/a/architm/Chunking_x_Streaming_SNNs/datasets/kfall_dataset/test', sampling_rate=constants.SAMPLING_RATE, window_size=constants.WINDOW_SIZE, window_slide=constants.WINDOW_SLIDE, windowing=False)
# test_loader = DataLoader(test_dataset, batch_size=constants.VAL_BATCH_SIZE, shuffle=False, drop_last=True)

# Create datasets first
train_dataset = KFallDataset(dataset_path='/common/home/users/a/architm/Chunking_x_Streaming_SNNs/datasets/kfall_dataset/train', 
                           sampling_rate=constants.SAMPLING_RATE, 
                           window_size=constants.WINDOW_SIZE, 
                           window_slide=constants.WINDOW_SLIDE, 
                           windowing=True)

test_dataset = KFallDataset(dataset_path='/common/home/users/a/architm/Chunking_x_Streaming_SNNs/datasets/kfall_dataset/test', 
                           sampling_rate=constants.SAMPLING_RATE, 
                           window_size=constants.WINDOW_SIZE, 
                           window_slide=constants.WINDOW_SLIDE, 
                           windowing=False)

# Calculate class counts
train_num_0, train_num_1 = calculate_class_weights(train_dataset, is_window=True)
val_num_0, val_num_1 = calculate_class_weights(test_dataset, is_window=False)

# Calculate weights
train_dataset_weights = torch.ones(2, dtype=torch.float, device=device)
val_dataset_weights = torch.ones(2, dtype=torch.float, device=device)

train_dataset_weights[0] = (train_num_0 + train_num_1) / (2 * train_num_0)
train_dataset_weights[1] = (train_num_0 + train_num_1) / (2 * train_num_1)

val_dataset_weights[0] = (val_num_0 + val_num_1) / (2 * val_num_0)
val_dataset_weights[1] = (val_num_0 + val_num_1) / (2 * val_num_1)

print(f"Training class counts: 0={train_num_0}, 1={train_num_1}")
print(f"Validation class counts: 0={val_num_0}, 1={val_num_1}")
print(f"Training Loss Weights: {train_dataset_weights}")
print(f"Validation Loss Weights: {val_dataset_weights}")

# Create dataloaders
train_loader = DataLoader(train_dataset, 
                         batch_size=constants.TRAIN_BATCH_SIZE, 
                         shuffle=True, 
                         drop_last=True)

test_loader = DataLoader(test_dataset, 
                        batch_size=constants.VAL_BATCH_SIZE, 
                        shuffle=False, 
                        drop_last=True)


snn_model = LIF_SNN(time_steps=constants.TIME_STEPS_PER_SAMPLE, v_reset=constants.V_RESET, bias=constants.BIAS, input_features=constants.INPUT_FEATURES)
snn_model = snn_model.to(device)

optimizer = torch.optim.Adam(params=snn_model.parameters(), lr=constants.LEARNING_RATE)
scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)

checkpoint_path = f'/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/saves/stream_snn_model_lif61616822_win{constants.WINDOW_SIZE:02d}_lc_sampling_lr{constants.LEARNING_RATE}_num_thresholds_{constants.NUM_THRESHOLDS}_wts_fixed_memory1.pt'
print(f"checkpoint_path: {checkpoint_path}")
log_dir = f'/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/logs/stream_snn_model_lif61616822_win{constants.WINDOW_SIZE:02d}_lc_sampling_lr{constants.LEARNING_RATE}_num_thresholds_{constants.NUM_THRESHOLDS}_wts_fixed_memory1/'
print(f"log_dir: {log_dir}")

writer = SummaryWriter(log_dir=log_dir)

def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        # torch.nn.init.trunc_normal_(m.weight, mean=0.0, std=0.1, a=0, b=1)
        # m.bias.data.fill_(0.0)


snn_model.apply(init_weights)
print(snn_model)
for name, param in snn_model.named_parameters():
  print(name)
  print(param.data)




with tqdm.trange(constants.NUM_EPOCHS) as pbar:
    for epoch in pbar:

        train_loss_sum = 0.0
        train_acc_sum = 0.0

        snn_model.train()
        for _, (window, target) in enumerate(train_loader):
            window = lc_sampling(window, num_thresholds=constants.NUM_THRESHOLDS) #Num Thresh = (1.0-0.0) / (mean+2*sd)
            # print(f"window.shape: {window.shape}")
            window = window.to(device) 
            target = target.to(device)

            # spike_memory = torch.zeros((constants.WINDOW_SIZE * constants.TIME_STEPS_PER_SAMPLE, constants.TRAIN_BATCH_SIZE, 2), device=device)

            # for i in range(0, constants.WINDOW_SIZE):
            #     input = window[:,i,:]
            #     encoded_input = rate(input, num_steps=constants.TIME_STEPS_PER_SAMPLE)
            #     print(f"encoded_input.shape:{encoded_input.shape}")
            #     spk = snn_model(encoded_input)

            #     spike_memory = torch.roll(spike_memory, shifts=-constants.TIME_STEPS_PER_SAMPLE, dims=0)
            #     spike_memory[-constants.TIME_STEPS_PER_SAMPLE:, :, :] = spk
            encoded_input = window.permute(1,0,2)
            # print(f"encoded_input.shape:{encoded_input.shape}")
            spike_memory = snn_model(encoded_input)
            spike_memory = spike_memory[len(spike_memory)-1:]
            # print(spike_memory.shape)

            loss = mse_count_loss(spk_out=spike_memory, targets=target, weight=train_dataset_weights)
            train_loss_sum += loss.item()

            acc = accuracy_rate(spike_memory, target)
            train_acc_sum += acc

            optimizer.zero_grad()  # zero out gradients
            loss.backward()  # calculate gradients
            optimizer.step()

            functional.reset_net(snn_model)
            


        avg_train_acc = train_acc_sum / len(train_loader)
        avg_train_loss = train_loss_sum / len(train_loader)



        # log avg_train_acc and avg_train_loss
        writer.add_scalar('Accuracy/Train', avg_train_acc, epoch)
        writer.add_scalar('Loss/Train', avg_train_loss, epoch)


            

        snn_model.eval()
        with torch.no_grad():

            avg_val_loss_sum_chunk = 0.0
            avg_val_acc_sum_chunk = 0.0

            for chunk_id, (chunk, labels) in enumerate(test_loader):
                
                chunk = chunk.to(device=device)
                # print(f"chunk.shape: {chunk.shape}")
                chunk = lc_sampling(chunk, num_thresholds=constants.NUM_THRESHOLDS)
                # print(f"chunk.shape: {chunk.shape}")
                labels = labels.to(device=device)
                # print(f"labels.shape:{labels.shape}")

                spike_memory = torch.zeros((constants.WINDOW_SIZE,constants.VAL_BATCH_SIZE, 2), device=device)

                val_acc_sum = 0
                val_loss_sum = 0

                encoded_input = chunk.permute(1,0,2)

                spk = snn_model(encoded_input)
                # print(spk.shape)

                for idx in range(len(chunk[0])):
                    # sample = chunk[:,idx,:]
                    # sample = rate(sample, num_steps=constants.TIME_STEPS_PER_SAMPLE)
                    target = labels[:,idx]

                    # spk = snn_model(sample)
                    spike_window = spk[idx,:,:]
                    # print(f"spike_window.shape:{spike_window.shape}")

                    # spike_memory = torch.roll(spike_memory, shifts=-constants.WINDOW_SLIDE, dims=0)
                    # spike_memory[-constants.WINDOW_SLIDE:, :, :] = spike_window
                    # # spike_memory[-constants.TIME_STEPS_PER_SAMPLE:, :, :] = torch.ones((constants.TIME_STEPS_PER_SAMPLE, constants.VAL_BATCH_SIZE, 2), device=device)
                    spike_memory = spike_window[None,:,:]
                    # print(spike_memory.shape)


                    loss = mse_count_loss(spk_out=spike_memory, targets=target, weight=val_dataset_weights)
                    val_loss_sum += loss.item()

                    acc = accuracy_rate(spike_memory, target)
                    val_acc_sum += acc
                    
                
                avg_val_loss_sum_chunk += val_loss_sum / len(chunk[0])
                avg_val_acc_sum_chunk += val_acc_sum / len(chunk[0])

                functional.reset_net(snn_model)
            
            avg_val_acc = avg_val_acc_sum_chunk / len(test_loader)
            avg_val_loss = avg_val_loss_sum_chunk / len(test_loader)

            # log avg_train_acc and avg_train_loss
            writer.add_scalar('Loss/Validation', avg_val_loss, epoch)
            writer.add_scalar('Accuracy/Validation', avg_val_acc, epoch)

            scheduler.step(avg_val_loss)

            pbar.set_postfix({
                'epoch': epoch,
                'train_loss': '{0:1.5f}'.format(avg_train_loss),
                'train_acc': '{:.5f}'.format(avg_train_acc),
                'val_loss': '{0:1.5f}'.format(avg_val_loss),
                'val_acc': '{:.5f}'.format(avg_val_acc)
            })
                
               
    
        torch.save(snn_model.state_dict(), checkpoint_path)

writer.close()