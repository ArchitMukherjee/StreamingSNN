import torch
import torch.nn as nn
from spikingjelly.activation_based import neuron, functional, surrogate, layer


class LIF_SNN(nn.Module):
    def __init__(self, time_steps, input_features, v_reset, bias, tau=1.1):
        super(LIF_SNN, self).__init__()
        self.time_steps = time_steps
        self.input_features = input_features
        self.tau = tau
        self.v_reset = v_reset
        self.bias = bias

        # Model Architecture: [6-2-2]

        self.mlp = nn.Sequential(
            nn.Linear(in_features=self.input_features, out_features=16, bias=self.bias),
            neuron.ParametricLIFNode(init_tau=tau, v_reset=self.v_reset, surrogate_function=surrogate.ATan()),

            torch.nn.Linear(in_features=16, out_features=16, bias=self.bias),
            neuron.ParametricLIFNode(init_tau=tau, v_reset=self.v_reset, surrogate_function=surrogate.ATan()),

            torch.nn.Linear(in_features=16, out_features=8, bias=self.bias),
            neuron.ParametricLIFNode(init_tau=tau, v_reset=self.v_reset, surrogate_function=surrogate.ATan()),

            torch.nn.Linear(in_features=8, out_features=2, bias=self.bias),
            neuron.ParametricLIFNode(init_tau=tau, v_reset=self.v_reset, surrogate_function=surrogate.ATan()),

            torch.nn.Linear(in_features=2, out_features=2, bias=self.bias),
            neuron.ParametricLIFNode(init_tau=tau, v_reset=self.v_reset, surrogate_function=surrogate.ATan())

        )

        functional.set_step_mode(self, step_mode='m')

        # if use_cupy:
        #     functional.set_backend(self, backend='cupy')


    def forward(self, x):
        x = self.mlp(x)
        return x