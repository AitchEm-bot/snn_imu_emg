"""Lava Processes for the multi-rate SNN. PYTHON 3.10 + lava-nc ONLY.

Kept in its own module because everything here imports ``lava`` at module scope,
and ``lava_build.export_snn`` has to stay importable from the training
interpreter (3.11), which has no lava. ``lava_build.build_lava_network``
imports this module lazily.

It also has to be its own module for a second reason: Lava discovers
ProcessModels by scanning the module in which the Process class is DEFINED
(``compiler_graphs.ProcGroupDiGraphs._find_proc_models_in_module``, which
matches on ``type(proc) is cls.implements_process`` -- an exact type match, not
a subclass check). Process and ProcessModel therefore have to live together.

WHY TWO OF THESE ARE CUSTOM RATHER THAN STOCK LAVA
--------------------------------------------------
The synapses are stock ``lava.proc.dense.Dense`` and the neuron arithmetic is
stock ``lava.proc.lif.models.PyLifModelBitAcc`` -- inherited, not reimplemented,
so the fixed-point dynamics are Lava's Loihi-1 model bit for bit (24-bit u/v,
12-bit decay, 6-bit MSB alignment of threshold and synaptic input, reset to
zero). Two behaviours are added on top, both because the reference PyTorch model
(src/sie/models/neurons.py, snn_branches.py) has them and a stock LIF does not:

1. ARRIVAL GATING. On a tick where a modality delivered no sample,
   ``SpikingBranch.step`` calls ``CubaLIF(..., active=False)``: the layer HOLDS
   u and v and emits nothing. A stock LIF fed a zero vector on that tick instead
   decays u by 25% and v by 3%. For the magnetometer -- idle on 94% of ticks --
   those are not the same network, and comparing their spike counts would
   measure the substitution rather than the quantisation.

2. WINDOW RESET. ``SpikingBranch.forward`` resets state at the start of every
   window. Running N windows back to back through one Lava graph (far cheaper
   than N graph builds) needs the same reset on the window boundary.

THE ONE-TICK DENSE DELAY. ``PyDenseModelBitAcc.run_spk`` sends ``a_buff``
BEFORE it receives, so every Dense adds one tick of pipeline latency; the
PyTorch model propagates through the whole stack within one tick. Layers
therefore carry a ``depth`` (number of Dense hops from the input) and index
their gate and their window boundary by ``j = time_step - 1 - depth``, the
window tick they are actually processing. That aligns the two models rather
than hiding the difference.
"""
from __future__ import annotations

import numpy as np

from lava.magma.core.decorator import implements, requires, tag
from lava.magma.core.model.py.model import PyLoihiProcessModel
from lava.magma.core.model.py.ports import PyInPort, PyOutPort
from lava.magma.core.model.py.type import LavaPyType
from lava.magma.core.process.ports.ports import InPort
from lava.magma.core.process.process import AbstractProcess
from lava.magma.core.process.variable import Var
from lava.magma.core.resources import CPU
from lava.magma.core.sync.protocols.loihi_protocol import LoihiProtocol
from lava.proc.lif.models import AbstractPyLifModelFixed
from lava.proc.lif.process import LIF


class GatedCubaLIF(LIF):
    """Loihi CUBA-LIF plus an arrival gate and a per-window state reset.

    Parameters beyond ``lava.proc.lif.LIF``
    ---------------------------------------
    gate : array of bool, length n_windows * window_ticks
        ``gate[j]`` is True on window ticks where this branch's modality
        delivered a sample. False means hold state and emit nothing.
    window_ticks : int
        Ticks per prediction window (222 for a 200 ms window at 1111 Hz).
    depth : int
        Number of Dense hops between the spike source and this layer. Used to
        undo Lava's one-tick-per-Dense pipeline delay when indexing ``gate``.
    """

    def __init__(self, *, shape, gate, window_ticks, depth,
                 du=0, dv=0, vth=10, name=None, **kwargs):
        gate = np.asarray(gate, dtype=bool)
        super().__init__(shape=shape, du=du, dv=dv, vth=vth, name=name,
                         gate=gate, window_ticks=int(window_ticks),
                         depth=int(depth), **kwargs)
        # Counted in-process. Lava's Var read-back ships one element per
        # channel message, so a full [neurons x ticks] raster would be far more
        # expensive than the simulation; only the count is needed for SynOps.
        self.spike_count = Var(shape=shape, init=0)
        # max |u|, max |v| over the run. u and v are 24-bit and WRAP on
        # overflow rather than saturating, which would silently corrupt the
        # spike counts. Reported so the check is a measurement, not a hope.
        self.peak_state = Var(shape=(2,), init=0)


@implements(proc=GatedCubaLIF, protocol=LoihiProtocol)
@requires(CPU)
@tag("bit_accurate_loihi", "fixed_pt")
class PyGatedCubaLifBitAcc(AbstractPyLifModelFixed):
    """Fixed-point model. The arithmetic is Lava's, not a reimplementation.

    Inherits ``subthr_dynamics`` (24-bit u/v with wraparound, 12-bit decay,
    6-bit MSB alignment of the synaptic input), ``scale_bias`` and
    ``reset_voltage`` from ``AbstractPyLifModelFixed`` -- the same base
    ``PyLifModelBitAcc`` uses -- and repeats only the four lines
    ``PyLifModelBitAcc`` adds on top of it (the 17-bit vth, its 6-bit shift and
    the ``v > vth`` test). It cannot subclass ``PyLifModelBitAcc`` directly:
    ``@implements`` refuses to rebind a ProcessModel that is already bound to a
    Process (decorator.py:41), which is what that class is to stock ``LIF``.

    Only ``run_spk`` is genuinely new, and only for the gate and the window
    reset.
    """

    s_out: PyOutPort = LavaPyType(PyOutPort.VEC_DENSE, np.int32, precision=24)
    vth: int = LavaPyType(int, np.int32, precision=17)
    spike_count: np.ndarray = LavaPyType(np.ndarray, np.int32, precision=32)
    peak_state: np.ndarray = LavaPyType(np.ndarray, np.int32, precision=32)

    def __init__(self, proc_params):
        super().__init__(proc_params)
        self.effective_vth = 0
        self._gate = np.asarray(proc_params["gate"], dtype=bool)
        self._window = int(proc_params["window_ticks"])
        self._depth = int(proc_params["depth"])

    def scale_threshold(self):
        """Loihi left-shifts vth by 6 bits to MSB-align it. Verbatim from
        PyLifModelBitAcc.scale_threshold."""
        self.effective_vth = np.left_shift(self.vth, self.vth_shift)
        self.isthrscaled = True

    def spiking_activation(self):
        return self.v > self.effective_vth

    def run_spk(self):
        # Always drain the input port, gated or not: a Dense upstream sends
        # every tick regardless, and skipping the recv deadlocks the runtime.
        a_in_data = self.a_in.recv()

        j = self.time_step - 1 - self._depth
        if j < 0 or j >= self._gate.size:
            # Pipeline fill / flush: this layer has no window tick to process.
            self.s_out.send(np.zeros(self.v.shape, dtype=bool))
            return

        if j % self._window == 0:
            self.u[:] = 0
            self.v[:] = 0

        if not self._gate[j]:
            # GATED. Hold u and v, emit nothing, cost nothing -- claim C1.
            self.s_out.send(np.zeros(self.v.shape, dtype=bool))
            return

        self.scale_bias()
        if not self.isthrscaled:
            self.scale_threshold()

        self.subthr_dynamics(activation_in=a_in_data)
        spikes = self.spiking_activation()
        self.reset_voltage(spike_vector=spikes)

        self.spike_count[:] = self.spike_count + spikes
        peak_u = int(np.abs(self.u).max())
        peak_v = int(np.abs(self.v).max())
        if peak_u > self.peak_state[0]:
            self.peak_state[0] = peak_u
        if peak_v > self.peak_state[1]:
            self.peak_state[1] = peak_v

        self.s_out.send(spikes)


class LeakyReadout(AbstractProcess):
    """Non-spiking leaky integrator -> 18 joint angles, one vector per window.

    Mirrors models/readout.py::LeakyIntegratorReadout:

        v[t] = (1 - voltage_decay) * v[t-1] + (W @ s[t] + b)
        output = mean of the last ``average_last`` v

    ``W @ s[t]`` arrives as an INTEGER from a fixed-point Dense and is scaled
    back by ``weight_step`` here. The membrane itself is accumulated in float:
    it is a non-spiking analog readout with no threshold, so there is no
    Loihi compartment to be bit-accurate to, and quantising it would add a
    rounding model the hardware does not specify. The quantisation this
    reports is therefore the 8-bit READOUT WEIGHTS, not the integrator.
    """

    def __init__(self, *, shape, n_windows, window_ticks, depth, warmup_ticks,
                 average_last, voltage_decay, weight_step, bias, name=None):
        bias = np.asarray(bias, dtype=float).reshape(-1)
        super().__init__(shape=shape, n_windows=int(n_windows),
                         window_ticks=int(window_ticks), depth=int(depth),
                         warmup_ticks=int(warmup_ticks),
                         average_last=int(average_last),
                         voltage_decay=float(voltage_decay),
                         weight_step=float(weight_step), bias=bias, name=name)
        self.a_in = InPort(shape=shape)
        self.predictions = Var(shape=(int(n_windows), shape[0]), init=0.0)


@implements(proc=LeakyReadout, protocol=LoihiProtocol)
@requires(CPU)
@tag("bit_accurate_loihi", "fixed_pt")
class PyLeakyReadout(PyLoihiProcessModel):
    a_in: PyInPort = LavaPyType(PyInPort.VEC_DENSE, np.int32, precision=24)
    predictions: np.ndarray = LavaPyType(np.ndarray, float)

    def __init__(self, proc_params):
        super().__init__(proc_params)
        self._n_windows = int(proc_params["n_windows"])
        self._window = int(proc_params["window_ticks"])
        self._depth = int(proc_params["depth"])
        self._warmup = int(proc_params["warmup_ticks"])
        self._average_last = int(proc_params["average_last"])
        self._decay = float(proc_params["voltage_decay"])
        self._step = float(proc_params["weight_step"])
        self._bias = np.asarray(proc_params["bias"], dtype=float)
        self._v = None
        self._tail = []

    def run_spk(self):
        a_in_data = self.a_in.recv()
        j = self.time_step - 1 - self._depth
        if j < 0 or j >= self._n_windows * self._window:
            return
        window_index, tick = divmod(j, self._window)

        if tick == 0:
            self._v = np.zeros(self._bias.shape, dtype=float)
            self._tail = []
        if tick < self._warmup:
            # snn_model.forward discards the settling transient BEFORE the
            # readout: membrane potentials start at zero, so the first ticks
            # describe the initial condition rather than the input.
            return

        drive = a_in_data.astype(float) * self._step + self._bias
        self._v = (1.0 - self._decay) * self._v + drive
        if tick >= self._window - self._average_last:
            self._tail.append(self._v.copy())
        if tick == self._window - 1 and self._tail:
            self.predictions[window_index, :] = np.mean(self._tail, axis=0)
