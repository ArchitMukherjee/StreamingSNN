import torch
import torch.nn as nn

from rockpool.nn.modules import LinearTorch, LIFTorch
from rockpool.nn.combinators import Sequential
from rockpool.parameters import Constant


class LIF_SNN(nn.Module):
    def __init__(self, Nin, Nhidden, ):
        super(LIF_SNN, self).__init__()

        self.net = Sequential(
            LinearTorch((Nin, Nin)),
            LIFTorch(Nin, **neuron_parameters),

            LinearTorch((Nin, Nhidden)),
            LIFTorch(Nhidden, **neuron_parameters),

            LinearTorch((Nhidden, Nout)),
            LIFTorch(Nout, **neuron_parameters)
        )


    def forward(self, x):
        x = self.mlp(x)
        # print(f"Mem Pot: {self.mlp[5].v.tolist()[0]}")
        return x

def SimpleNet(Nin, Nhidden, Nout):
    neuron_parameters = {
        'tau_syn': Constant(20e-3),
        'threshold': Constant(1.),
        'dt': 10e-3,                    #10 ms
    }
    return Sequential(
        LinearTorch((Nin, Nin)),
        LIFTorch(Nin, **neuron_parameters),

        LinearTorch((Nin, Nhidden)),
        LIFTorch(Nhidden, **neuron_parameters),

        LinearTorch((Nhidden, Nout)),
        LIFTorch(Nout, **neuron_parameters)
    )