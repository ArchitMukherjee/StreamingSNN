# StreamingSNN: Efficient Continuous Inference with Spiking Neural Networks

**StreamingSNN** explores a continuous, sample-by-sample inference paradigm for time-series sensor data using **Spiking Neural Networks (SNNs)**. Instead of repeatedly processing overlapping input windows, the framework feeds each incoming sample into an SNN once and applies temporal aggregation to its **output spike train**.

The goal is to reduce redundant computation in continuous sensing without sacrificing classification accuracy, particularly for resource-constrained and neuromorphic edge devices.

## Motivation

Conventional time-series classifiers often use overlapping sliding windows. When the window advances, many sensor samples are processed again, even though they were already included in earlier windows. This redundancy becomes especially costly when frequent predictions are required.

SNNs inherently update their internal states sequentially, one timestep at a time. StreamingSNN takes advantage of that property to decouple **continuous input processing** from **window-based output interpretation**.

## Approach

| Window-based inference | StreamingSNN inference |
| --- | --- |
| Forms overlapping windows of incoming sensor samples. | Processes each incoming sample once, in chronological order. |
| Reprocesses samples shared by consecutive windows. | Carries the SNN's temporal state forward across timesteps. |
| Runs inference over each input window. | Aggregates the output spike train over the desired decision interval. |

The experiments train SNNs on labeled windows and evaluate them on **unwindowed, continuous test streams**. This distinguishes the streaming inference procedure from conventional sliding-window evaluation.

## Experiments and Results

### 1. SisFall: Continuous Activity Classification

The SisFall experiment studies transitions between walking and jogging. Data from **23 participants** were organized into continuous streams, with **17 streams for training and 6 held-out streams for testing** (participant-disjoint evaluation). Each test stream contains **40,000 samples**, and the sampling rate is **100 Hz**.

For a 50-sample decision window and a 12-sample stride (**75% overlap**, as reported in the slides):

| Metric | Streaming inference | Window-based inference |
| --- | ---: | ---: |
| Accuracy | **89.50%** | 86.75% |
| F1-score | **0.8988** | 0.8680 |
| Synaptic operations (SOPs) per chunk | **0.168 M** | 0.688 M |

**Key result:** Streaming inference achieved **2.75 percentage points higher accuracy** while requiring approximately **4.1× fewer SOPs** (**75.6% reduction**).

The slides also report a more highly overlapping setting (50-sample window, 1-sample stride, approximately 98% overlap), where the SOP counts were **0.168 M** for streaming inference and **8.254 M** for window-based inference—approximately **49× fewer SOPs**.

### 2. Computational Fabric Knee Brace: Edge Deployment

The project also evaluates inference on the **self-collected Computational Fabric Knee Brace dataset**, using two embedded/neuromorphic implementations:

- **ESP32:** An INT8-quantized CNN deployed with TensorFlow Lite Micro.
- **SynSense Xylo:** An SNN deployed on neuromorphic hardware using the Rockpool workflow.

Selected measurements from the presentation:

| Platform | Clock frequency | Reported power | Accuracy | Inference time |
| --- | ---: | ---: | ---: | ---: |
| ESP32 (quantized CNN) | 10 MHz | **2.330 mW** (IC power) | 86.01% (quantized) | 407.890 ms |
| Xylo (SNN) | 12.5 MHz | **0.800 mW** (core power) | 84.03% | 0.546 s |

The **Xylo core power** at 12.5 MHz is approximately **2.9× lower** than the **ESP32 IC power** at 10 MHz. These are *different power measurement scopes*, however, and should not be interpreted as a directly equivalent whole-device power comparison. The slides also report **0.382 mW Xylo I/O power** at 12.5 MHz.

The Xylo experiment used a **350-parameter SNN (16–4–2)**, **128 timesteps**, and **2,380 test samples**, at a 100 Hz sampling rate.

## Repository Structure

```text
StreamingSNN/
├── model_sisfall/                 # SisFall models and experiments
├── model_kfall_dataset/          # Knee/fall dataset modeling experiments
├── TFLite_Micro/                 # TensorFlow Lite Micro / embedded deployment
├── Xylo_Rockpool/                # Xylo neuromorphic deployment workflow
├── sisfall_dataset_preprocessing.py
└── README.md
```

The directory names above reflect the current repository layout. Consult the scripts and notebooks in the respective directories for experiment-specific preprocessing, model configuration, and execution details.

## Reproducing the Work

1. **Prepare the data.** Obtain the relevant datasets and inspect `sisfall_dataset_preprocessing.py` for the SisFall preprocessing workflow. The self-collected Knee Brace data may need to be obtained separately.
2. **Run the modeling experiments.** Explore `model_sisfall/` for the SisFall experiments and `model_kfall_dataset/` for knee/fall-related modeling.
3. **Explore edge implementations.** See `TFLite_Micro/` for ESP32-related deployment and `Xylo_Rockpool/` for the neuromorphic workflow.
4. **Compare results.** Evaluate accuracy, F1-score, SOPs, inference latency, and measured power under the corresponding experimental configurations.

> **Note:** The slides do not specify a unified installation command, dependency versions, or a single end-to-end execution script. Exact setup and run commands should be verified against the implementation files before being added here.

## Related Publication

Hemanth Sabbella, Archit Mukherjee, T. Jeck Chuang, H. Yee Low, Dong Ma, and Archan Misra. **“Improving the Responsiveness of Fall Detection using Spiking Neural Networks.”** CoMoRea Workshop, IEEE PerCom 2025.

## Authors

Project repository maintained by [Archit Mukherjee](https://github.com/ArchitMukherjee).

## Acknowledgment

This README summarizes the StreamingSNN project presentation and the experiment results reported in those slides. The numerical comparisons refer to the specific configurations described above.
