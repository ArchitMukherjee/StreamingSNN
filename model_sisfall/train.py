import tqdm
import constants
import torch
from dataloader import SisFallDatasetWindows, SisFallDatasetChunks
from torch.utils.data import DataLoader
from models import PLIF_SNN
from torch.optim import Adam, lr_scheduler
from torch.utils.tensorboard import SummaryWriter
import snntorch as snn
import snntorch.functional as SF
from utils import streaming_mse_count_loss, streaming_accuracy, lc_sampling_fast
from spikingjelly.activation_based import neuron, encoding, functional, surrogate, layer
import matplotlib.pyplot as plt

torch.manual_seed(constants.SEED)

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"Available Device: {device}")

# num_epochs = 30
# num_steps = 10
# train_batch_size = 4
# val_batch_size = 1
# memory_size = 50

train_dataset = SisFallDatasetWindows('/Users/archit/Documents/Projects/StreamingSNN-HARDetection/sisfall_processed_data/train_windows')
print(len(train_dataset))
train_loader = DataLoader(train_dataset, batch_size=constants.TRAIN_BATCH_SIZE, shuffle=True, drop_last=True)

test_dataset = SisFallDatasetChunks('/Users/archit/Documents/Projects/StreamingSNN-HARDetection/sisfall_processed_data/test')
test_loader = DataLoader(test_dataset, batch_size=constants.VAL_BATCH_SIZE, shuffle=False, drop_last=True)

snn_model = PLIF_SNN(input_features=constants.INPUT_FEATURES, v_reset=constants.V_RESET, bias=constants.BIAS)
snn_model = snn_model.to(device)

optimizer = Adam(params=snn_model.parameters(), lr=constants.LEARNING_RATE)
scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)
loss_fn = SF.mse_count_loss(correct_rate=0.7, incorrect_rate=0.3)

checkpoint_name = 'snn_model_first_trial'
checkpoint_path = f'./checkpoints/{checkpoint_name}.pt'
log_dir = f'./logs/{checkpoint_name}/'

writer = SummaryWriter(log_dir=log_dir)

for name, param in snn_model.named_parameters():
    print(name)
    print(param.data)


# print(len(train_loader))

with tqdm.trange(constants.NUM_EPOCHS) as pbar:
    for epoch in pbar:
        
        # snn_model.train()
        
        # train_loss_sum = 0
        # train_acc_sum = 0

        # for _, (sample, target) in enumerate(train_loader):
        #     sample = sample.to(device)
        #     spikes_up, spikes_down = lc_sampling_fast(sample, n_levels=constants.NUM_LEVELS)
        #     # print(sample.shape)
        #     # print(spikes_up.shape)
        #     # print(spikes_down.shape)
        #     encoded_input = torch.cat([spikes_up, spikes_down], dim=2)
        #     # print(encoded_input.shape)
        #     # plt.subplot(2,1,1)
        #     # plt.plot(sample[0,:,0].cpu())
        #     # plt.ylim([0,1])

        #     # plt.subplot(2,1,2)
        #     # plt.plot(spikes_up[:,0,0].cpu(), color='red')
        #     # plt.plot(spikes_down[:,0,0].cpu(), color='blue')

        #     # plt.show()
        #     # plt.close()


        #     # sample = torch.permute(sample, [1,0,2])
        #     target = target.to(device)

        #     spk = snn_model(encoded_input)


        #     loss = loss_fn(spk_out=spk, targets=target)
        #     train_loss_sum += loss.item()
        #     # print(loss)

        #     acc = SF.accuracy_rate(spk_out=spk, targets=target)
        #     train_acc_sum += acc

        #     optimizer.zero_grad()
        #     loss.backward()
        #     optimizer.step()

        #     functional.reset_net(snn_model)
        
        # avg_train_acc = train_acc_sum / len(train_loader)
        # avg_train_loss = train_loss_sum / len(train_loader)

        # writer.add_scalar('Loss/Train', avg_train_loss, epoch)
        # writer.add_scalar('Accuracy/Train', avg_train_acc, epoch)


        snn_model.eval()
        with torch.no_grad():

            test_loss_sum = 0
            test_acc_sum = 0

            for idx, (chunk, target) in enumerate(test_loader):
                if idx==1:
                    break
                chunk = chunk.to(device)
                # chunk = torch.permute(chunk, [1,0,2])
                spikes_up, spikes_down = lc_sampling_fast(chunk, n_levels=constants.NUM_LEVELS)
                encoded_input = torch.cat([spikes_up, spikes_down], dim=2)
                # print(spikes_up.shape)
                # print(spikes_down.shape)
                # print(encoded_input.shape)
                plt.rcParams["figure.figsize"] = [20, 5]
                plt.subplot(2,1,1)
                plt.plot(chunk[0,:,0].cpu())
                plt.plot(target[0,:])
                plt.ylim([0,1])

                plt.subplot(2,1,2)
                plt.plot(spikes_up[:,0,0].cpu(), color='red', linewidth=0.01)
                plt.plot(spikes_down[:,0,0].cpu(), color='blue', linewidth=0.01)

                plt.show()
                plt.close()
                target = target.to(device)

                spk = snn_model(encoded_input)
                # print(spk.shape)
                print(spk)

                loss = streaming_mse_count_loss(spk_out=spk, targets=target, memory=constants.MEMORY_SIZE)
                test_loss_sum += loss
                # print(loss)

                acc = streaming_accuracy(spk_out=spk, targets=target, memory=constants.MEMORY_SIZE)
                test_acc_sum += acc
            
            avg_test_acc = test_acc_sum / len(test_loader)
            avg_test_loss = test_loss_sum / len(test_loader)

            # log avg_train_acc and avg_train_loss
            writer.add_scalar('Loss/Validation', avg_test_loss, epoch)
            writer.add_scalar('Accuracy/Validation', avg_test_acc, epoch)

            scheduler.step(avg_test_loss)

        pbar.set_postfix({
            'epoch': epoch,
            'train_loss': '{0:1.5f}'.format(avg_train_loss),
            'train_acc': '{:.5f}'.format(avg_train_acc),
            'val_loss': '{0:1.5f}'.format(avg_test_loss),
            'val_acc': '{:.5f}'.format(avg_test_acc)
        })

        torch.save(snn_model.state_dict(), checkpoint_path)

writer.close()


        




