"""CUBA-LIF neuron with a surrogate gradient, in plain PyTorch.

WHY NOT lava-dl SLAYER DIRECTLY. lava-dl pins ``python >=3.10,<3.11``. Making it
the only training path would mean the entire pipeline -- windowing, encoding,
training, energy accounting -- could not run at all without that exact
interpreter. So training runs here, on the same CUBA dynamics Loihi implements,
and ``neuromorphic/lava_build.py`` exports the trained weights into a Lava graph
for the hardware-faithful simulation. Only that last step needs 3.10.

The dynamics are Loihi's, not a generic LIF:

    current[t] = (1 - current_decay) * current[t-1] + W @ spikes_in[t]
    voltage[t] = (1 - voltage_decay) * voltage[t-1] + current[t]
    spike[t]   = voltage[t] >= threshold
    voltage[t] = voltage[t] * (1 - spike[t])            # reset to zero

Two state variables, not one. The current compartment is what makes the neuron
integrate an input over several ticks rather than only on the tick it arrives,
and it is the reason a sparse spike train still drives the membrane.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _SurrogateSpike(torch.autograd.Function):
    """Heaviside forward, fast-sigmoid derivative backward.

    The forward spike is a hard threshold -- that is what the hardware does and
    what the spike counts must reflect. Only the backward pass is smoothed, so the
    gradient exists without the forward pass becoming a rate approximation.
    """

    @staticmethod
    def forward(ctx, voltage, threshold, tau_grad, scale_grad):
        ctx.save_for_backward(voltage)
        ctx.threshold = threshold
        ctx.tau_grad = tau_grad
        ctx.scale_grad = scale_grad
        return (voltage >= threshold).to(voltage.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (voltage,) = ctx.saved_tensors
        distance = (voltage - ctx.threshold) / ctx.tau_grad
        surrogate = ctx.scale_grad / (1.0 + distance.abs()) ** 2
        return grad_output * surrogate, None, None, None


def spike_fn(voltage, threshold: float, tau_grad: float = 1.0, scale_grad: float = 1.0):
    return _SurrogateSpike.apply(voltage, threshold, tau_grad, scale_grad)


class CubaLIF(nn.Module):
    """A layer of CUBA-LIF neurons. Stateful across ticks within one window.

    ``forward`` takes ONE tick and returns ONE tick of spikes, so the caller owns
    the time loop. That is deliberate: the multi-rate clock decides which ticks a
    branch integrates on, and a module that swallowed the whole sequence would
    have to be told the gating pattern anyway.
    """

    def __init__(self, n_neurons: int, cfg: dict | None = None):
        super().__init__()
        cfg = cfg or {}
        self.n_neurons = int(n_neurons)
        self.threshold = float(cfg.get("threshold", 1.25))
        self.current_decay = float(cfg.get("current_decay", 0.25))
        self.voltage_decay = float(cfg.get("voltage_decay", 0.03))
        self.tau_grad = float(cfg.get("tau_grad", 1.0))
        self.scale_grad = float(cfg.get("scale_grad", 1.0))
        self.current: torch.Tensor | None = None
        self.voltage: torch.Tensor | None = None
        # Counters for the energy model. Incremented only on ticks the neuron
        # actually updates, which is the whole point of gating.
        self.n_spikes = 0
        self.n_neuron_updates = 0

    def reset_state(self, batch_size: int, device, dtype=torch.float32) -> None:
        shape = (batch_size, self.n_neurons)
        self.current = torch.zeros(shape, device=device, dtype=dtype)
        self.voltage = torch.zeros(shape, device=device, dtype=dtype)

    def reset_counters(self) -> None:
        self.n_spikes = 0
        self.n_neuron_updates = 0

    def forward(self, input_current: torch.Tensor, active: bool = True) -> torch.Tensor:
        """One tick. ``active=False`` holds state and emits nothing.

        Holding rather than feeding zeros is the difference the energy claim rests
        on. A zero input through a live neuron still decays the membrane and still
        costs a neuron update on the hardware; a gated neuron costs nothing.
        """
        if self.current is None:
            self.reset_state(input_current.shape[0], input_current.device, input_current.dtype)

        if not active:
            return torch.zeros_like(self.voltage)

        self.current = (1.0 - self.current_decay) * self.current + input_current
        self.voltage = (1.0 - self.voltage_decay) * self.voltage + self.current

        spikes = spike_fn(self.voltage, self.threshold, self.tau_grad, self.scale_grad)
        # Reset by subtraction of the threshold is the other common convention;
        # Loihi resets to zero, so that is what is implemented here.
        self.voltage = self.voltage * (1.0 - spikes.detach())

        self.n_spikes += int(spikes.detach().sum().item())
        self.n_neuron_updates += int(spikes.shape[0] * spikes.shape[1])
        return spikes
