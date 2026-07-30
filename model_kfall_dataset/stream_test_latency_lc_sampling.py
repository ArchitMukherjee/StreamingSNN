import os 
import sys
import copy
import numpy as np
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
                           windowing=False,
                           plotting=True)
test_loader = DataLoader(test_dataset, 
                        batch_size=constants.VAL_BATCH_SIZE, 
                        shuffle=False, 
                        drop_last=True)

checkpoint_path = f'/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/saves/stream_snn_model_lif61616822_win{constants.WINDOW_SIZE:02d}_lc_sampling_lr{constants.LEARNING_RATE}_num_thresholds_{constants.NUM_THRESHOLDS}_wts_fixed.pt'
save_dir = f"/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/results/stream_snn_model_lif61616822_win{constants.WINDOW_SIZE:02d}_lc_sampling_lr{constants.LEARNING_RATE}_num_thresholds_{constants.NUM_THRESHOLDS}_wts_fixed_comparision"

# checkpoint_path = f'/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/saves/chunk_snn_model_lif61616822_win{constants.WINDOW_SIZE:02d}_lc_sampling_lr{constants.LEARNING_RATE}_num_thresholds_{constants.NUM_THRESHOLDS}_wts_fixed.pt'
# save_dir = f"/common/home/users/a/architm/Chunking_x_Streaming_SNNs/model_kfall_dataset/results/chunk_snn_model_lif61616822_win{constants.WINDOW_SIZE:02d}_lc_sampling_lr{constants.LEARNING_RATE}_num_thresholds_{constants.NUM_THRESHOLDS}_wts_fixed"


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

spike_record = []
label_record = []

total_spike_count = 0.0
# print(f'net={snn_model}')
snn_model.eval()
with torch.no_grad():

    for chunk_idx, (chunks, labels) in enumerate(test_loader):
    
        chunks = chunks.to(device=device)
        chunks = lc_sampling(chunks, num_thresholds=constants.NUM_THRESHOLDS)
        labels = labels.to(device=device)
        
        spike_record_chunk = []
        label_record_chunk = []
        

        encoded_input = chunks.permute(1,0,2)
        spk = snn_model(encoded_input)

        # for idx in range(len(chunks[0])):
        #     sample = chunks[:, idx, :]
        #     sample = rate(sample, num_steps=constants.TIME_STEPS_PER_SAMPLE)
        #     target = labels[:, idx]

        #     spk = snn_model(sample)

        #     label_record_chunk.append(target.item())
        
        # print(len(label_record_chunk))

        label_record.append(labels[0,:].tolist())
        spike_record.append([spike_seq_monitor['mlp.1'], spike_seq_monitor['mlp.3'], spike_seq_monitor['mlp.5'], spike_seq_monitor['mlp.7'], spike_seq_monitor['mlp.9']])

        spike_seq_monitor.clear_recorded_data()
        functional.reset_net(snn_model)

spike_seq_monitor.remove_hooks()
del spike_seq_monitor

print(len(spike_record))
print(len(spike_record[0]))
print(len(spike_record[0][0]))
print(spike_record[0][0][0].shape)

print(len(label_record))
print(len(label_record[0]))
# spike_record_array = np.asarray(spike_record)
# print(spike_record_array.shape)
prediction_record_per_window = []
label_record_per_window = []

for chunk_idx in range(len(test_loader)):
    # print(f"Chunk ID: {chunk_idx:02d}")
    spike_record_chunk = spike_record[chunk_idx]
    label_record_chunk = label_record[chunk_idx]

    # output_layer_spikes = torch.stack(spike_record_chunk[-1][0])
    output_layer_spikes = spike_record_chunk[-1][0]

    for sample_idx in range(constants.WINDOW_SIZE-1,len(label_record_chunk),constants.WINDOW_SLIDE):
        
        output_spike_record_window = output_layer_spikes[sample_idx-constants.WINDOW_SIZE+1:sample_idx+1]
        output_spike_record_window = output_spike_record_window.reshape(-1, output_spike_record_window.shape[-1])
        output_spike_record_window_cumsum = torch.cumsum(output_spike_record_window, dim=0)
        prediction_window = torch.argmax(output_spike_record_window_cumsum, dim=1, keepdim=True)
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

# WINDOW_SLIDE = 1
# average_accuracy_per_window_chunk = np.asarray([0.6217385036759406, 0.665561481908606, 0.6843376099178319, 0.6937436932391524, 0.7063932535678247, 0.7123396280813031, 0.7193671615972322, 0.7298183652875883, 0.7332420354620153, 0.7450987458555571])
average_accuracy_per_window_chunk_snn_streaming_pipeline = np.asarray([0.5824320264383356, 0.6141655400330479, 0.599444194081418, 0.6160808171849181, 0.6104476490911822, 0.6259576385759351, 0.6232161634369836, 0.6348580441640379, 0.6347453808021631, 0.6444719843773472, 0.6475138951479645, 0.6551750037554454, 0.6584422412498122, 0.6643758449752141, 0.6680186270091633, 0.6743277752741476, 0.6796605077362176, 0.6865705272645336, 0.6924665765359772, 0.6990386059786691, 0.7056857443292774, 0.7119573381403035, 0.7196560012017426, 0.7250262881177708, 0.7317109809223374, 0.7394471984377348, 0.7440288418206399, 0.7506759801712483, 0.7552576235541535, 0.7616794351810124, 0.7682890190776626, 0.7738470782634821, 0.7788793750938862, 0.7834610184767914, 0.7896950578338591, 0.7938260477692655, 0.799083671323419, 0.8043037404236142, 0.809448700615893, 0.81399278954484, 0.8191001952831606, 0.8233062941264834, 0.8290896800360523, 0.833108006609584, 0.8385909568874869, 0.841107105302689, 0.8438110259876821, 0.8479795703770467, 0.8513970256872465, 0.8538005107405738])
average_accuracy_per_window_stream_snn_streaming_pipeline = np.asarray([0.5814556106354214, 0.6139402133092985, 0.5997070752591257, 0.6175454408892894, 0.6131515697761755, 0.624530569325522, 0.6234790446146913, 0.6330178759200841, 0.6354589154273697, 0.6455986179960943, 0.6469505783385909, 0.6559260928346102, 0.6597566471383506, 0.6671548745681238, 0.6714736367733213, 0.6791347453808022, 0.6840168243953733, 0.6889740123178609, 0.6953582694907616, 0.7015547543938712, 0.707187922487607, 0.7136472885684242, 0.7210079615442392, 0.727091783085474, 0.7337389214360823, 0.7388087727204447, 0.7452681388012619, 0.7520654949677031, 0.7573606729758149, 0.763331831155175, 0.7679134745380802, 0.7748610485203545, 0.7790671473636773, 0.7863527114315758, 0.7889815232086526, 0.7959666516448851, 0.7999098693105002, 0.8067072254769415, 0.8111762054979721, 0.8179360072104551, 0.8197761754544088, 0.8264233138050173, 0.8281883731410545, 0.8350608382154123, 0.8377272044464473, 0.8421586300135196, 0.8462520654949677, 0.8499699564368334, 0.8528240949376596, 0.8555280156226528])
average_accuracy_per_window_chunk_snn_chunk_pipeline = np.asarray([0.37398496240601503, 0.3894736842105263, 0.5222556390977443, 0.5161278195488722, 0.5454887218045112, 0.5391353383458647, 0.549360902255639, 0.5543233082706767, 0.5627067669172933, 0.5688345864661654, 0.5752255639097744, 0.5823308270676691, 0.5894360902255639, 0.5964661654135338, 0.6042105263157894, 0.6120676691729323, 0.6177067669172932, 0.6279699248120301, 0.6365413533834586, 0.6471428571428571, 0.6565413533834586, 0.6692857142857143, 0.6775187969924812, 0.6859398496240602, 0.6939473684210526, 0.7031578947368421, 0.7138345864661654, 0.72296992481203, 0.7316917293233083, 0.7376691729323308, 0.7467293233082707, 0.7549248120300752, 0.7619924812030076, 0.7690977443609023, 0.7760526315789473, 0.7825187969924812, 0.7899624060150376, 0.7973308270676692, 0.8012406015037594, 0.8071804511278196, 0.8127067669172933, 0.8169548872180451, 0.8232706766917294, 0.8284586466165413, 0.8322932330827068, 0.8373308270676691, 0.8412781954887218, 0.8447744360902255, 0.8470300751879699, 0.8493984962406015])
average_accuracy_per_window_stream_snn_chunk_pipeline = np.asarray([0.37398496240601503, 0.3894736842105263, 0.5222556390977443, 0.5161278195488722, 0.5454887218045112, 0.5391353383458647, 0.549360902255639, 0.5543233082706767, 0.5627067669172933, 0.5688345864661654, 0.5752255639097744, 0.5823308270676691, 0.5894360902255639, 0.5964661654135338, 0.6042105263157894, 0.6120676691729323, 0.6177067669172932, 0.6279699248120301, 0.6365413533834586, 0.6471428571428571, 0.6565413533834586, 0.6692857142857143, 0.6775187969924812, 0.6859398496240602, 0.6939473684210526, 0.7031578947368421, 0.7138345864661654, 0.72296992481203, 0.7316917293233083, 0.7376691729323308, 0.7467293233082707, 0.7549248120300752, 0.7619924812030076, 0.7690977443609023, 0.7760526315789473, 0.7825187969924812, 0.7899624060150376, 0.7973308270676692, 0.8012406015037594, 0.8071804511278196, 0.8127067669172933, 0.8169548872180451, 0.8232706766917294, 0.8284586466165413, 0.8322932330827068, 0.8373308270676691, 0.8412781954887218, 0.8447744360902255, 0.8470300751879699, 0.8493984962406015])
# average_accuracy_per_window_chunk = np.asarray([0.5336134453781513, 0.5075709529094656, 0.5057872205485968, 0.5066989059774853, 0.5091961312827018, 0.5091168542888853, 0.511851910575551, 0.5133978119549707, 0.5145869668622166, 0.5157761217694625, 0.518273347074679, 0.5188679245283019, 0.5202949104169969, 0.5233867131758364, 0.5256461074996036, 0.5280640558110037, 0.5300459806564135, 0.5293721262089741, 0.5319882670049152, 0.534762961788489, 0.5380529570318694, 0.5394799429205644, 0.5423735531948628, 0.5439590930711907, 0.5460995719042334, 0.5465355953702236, 0.5478833042651022, 0.5491120976692564, 0.5525210084033614, 0.5587046139210401, 0.5612414777231647, 0.5626288251149516, 0.5639368955129221, 0.5661566513397812, 0.5672665292532107, 0.5684556841604567, 0.568733153638814, 0.5707150784842239, 0.571745679403837, 0.5740050737276042, 0.5763041065482797, 0.5815363881401617, 0.5865308387505945, 0.5911685428888537, 0.5961233550023783, 0.5998493737117488, 0.6044078008561915, 0.6095211669573489, 0.6128904391945458, 0.6195100681782146, 0.6241874108133819, 0.6290629459330902, 0.6317980022197558, 0.6361185983827493, 0.6405977485333756, 0.6455525606469003, 0.6491993023624544, 0.653955921991438, 0.6577215791977168, 0.6625971143174251, 0.6683050578722055, 0.6746868558744252, 0.6784921515776122, 0.6844379261138418, 0.6883621373077533, 0.6939511653718091, 0.6976375455842715, 0.7017995877596321, 0.7047328365308387, 0.7105993340732519, 0.714047883304265, 0.7199143808466782, 0.7238385920405899, 0.7282781036943079, 0.7331536388140162, 0.738148089424449, 0.7427857935627081, 0.7484540986205803, 0.7529728872681148, 0.758641192325987, 0.761059140637387, 0.7669652766767084, 0.7721579197716822, 0.7770334548913905, 0.7804423656254955, 0.7846836847946725, 0.7892024734422071, 0.7957031869351514, 0.7978436657681941, 0.8026399238940859, 0.8056524496591089, 0.808664975424132, 0.8121531631520533, 0.8158395433645156, 0.8212700174409386, 0.8237276042492468, 0.8262248295544633, 0.8298319327731093, 0.8311003646741716, 0.8352624068495322])


# WINDOW_SLIDE = 10


plt.figure(figsize=(6, 4))
plt.plot(average_accuracy_per_window*100, marker='o', linestyle='-', label="Streaming input to Streaming Model")
plt.plot(average_accuracy_per_window_chunk_snn_streaming_pipeline*100, marker='o', linestyle='-', label="Streaming input to Chunking Model")
plt.plot(average_accuracy_per_window_chunk_snn_chunk_pipeline*100, marker='o', linestyle='-', label="Chunking input to Chunking Model")
plt.plot(average_accuracy_per_window_stream_snn_chunk_pipeline*100, marker='o', linestyle='-', label="Chunking input to Streaming Model")
plt.xlabel('Time Steps')
plt.ylabel('Accuracy(%)')
plt.ylim(50.0, 100.0)
plt.title('Accuracy variation accross window/memory')
plt.grid(True)
plt.legend()
plt.tight_layout()

save_path = os.path.join(save_dir, f"latency_plot_window_size_{constants.WINDOW_SIZE}.png")
plt.savefig(save_path)
plt.close()

# print(average_accuracy_per_window)
# print(average_accuracy_per_window.shape)
print(f"Mean Accuracy: {np.mean(average_accuracy_per_window)}")


 