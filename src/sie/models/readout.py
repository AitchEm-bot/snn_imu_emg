"""Non-spiking leaky-integrator readout -> 18-DOF joint angles.

Spike-count readout is too coarse for continuous finger kinematics: with 128
integration ticks a spike-count head resolves at best 1/128 of the output range,
and CyberGlove DOFs need finer than that. A non-spiking leaky integrator gives a
genuinely continuous output and is standard practice for SLAYER regression.

It does real MACs, so metrics/macs.readout_macs() costs it and energy.py includes
it. Small, but excluding it would be exactly the selective accounting the energy
module exists to prevent.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LeakyIntegratorReadout(nn.Module):
    """v[t] = (1 - decay) * v[t-1] + W @ s[t]; returns the final membrane potential.

    No threshold and no reset -- the membrane potential IS the output. Averaging
    the last ``average_last`` ticks trades a little responsiveness for a lot of
    variance reduction, which matters because the input is a sparse spike train.
    """

    def __init__(self, n_inputs: int, n_outputs: int = 18,
                 voltage_decay: float = 0.05, average_last: int = 8) -> None:
        super().__init__()
        self.weights = nn.Linear(n_inputs, n_outputs, bias=True)
        self.voltage_decay = float(voltage_decay)
        self.average_last = int(average_last)
        self.n_inputs, self.n_outputs = int(n_inputs), int(n_outputs)

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        """``spikes`` [B, n_inputs, T] -> [B, n_outputs]."""
        batch, _, ticks = spikes.shape
        voltage = torch.zeros(batch, self.n_outputs, device=spikes.device, dtype=spikes.dtype)

        tail = []
        for t in range(ticks):
            voltage = (1.0 - self.voltage_decay) * voltage + self.weights(spikes[:, :, t])
            if t >= ticks - self.average_last:
                tail.append(voltage)
        return torch.stack(tail, dim=0).mean(dim=0) if tail else voltage


class ClassificationReadout(nn.Module):
    """Spike-count head. DEBUG FALLBACK ONLY.

    Use this to prove the encoders, clock and Lava graph work before fighting the
    regression objective. Do not report it as the result -- the target is 18-DOF
    regression, and a classification number is not comparable to one.
    """

    def __init__(self, n_inputs: int, n_classes: int = 10) -> None:
        super().__init__()
        self.weights = nn.Linear(n_inputs, n_classes, bias=True)
        self.n_classes = int(n_classes)

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        return self.weights(spikes.sum(dim=2))
