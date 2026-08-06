"""SynOps counting -- the number the entire energy claim is built on.

A mispaired fan-out is wrong by the ratio of two layer widths and nothing else in
the pipeline would catch it, so the pairing is tested directly against hand
arithmetic rather than against another implementation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sie.metrics.synops import (                    # noqa: E402
    SynOpsCounter, conv1d_fanout, dense_fanout,
)


def test_dense_fanout_is_the_output_width():
    """One spike into a Linear(64, 128) costs 128 synaptic operations."""
    assert dense_fanout(nn.Linear(64, 128, bias=False)) == 128


def test_conv1d_fanout_accounts_for_kernel_and_stride():
    layer = nn.Conv1d(8, 16, kernel_size=5, stride=1, bias=False)
    fanout = conv1d_fanout(layer)
    assert fanout == pytest.approx(16 * 5, rel=0.01)


def test_synops_equals_spikes_times_fanout():
    """The definition, checked against arithmetic rather than another function."""
    spiking = nn.Identity()
    weights = nn.Linear(32, 64, bias=False)

    counter = SynOpsCounter()
    counter.register(spiking, weights, "layer0")

    with counter:
        # 10 samples x 7 ticks, exactly 3 units active per tick.
        spikes = torch.zeros(10, 32, 7)
        spikes[:, :3, :] = 1.0
        spiking(spikes)

    report = counter.report(n_predictions=10)
    expected_spikes = 10 * 3 * 7
    assert report.total_spikes == pytest.approx(expected_spikes)
    assert report.total_synops == pytest.approx(expected_spikes * 64)


def test_per_prediction_refuses_without_n_predictions():
    """Normalising by timesteps instead of predictions understates cost by T.

    That is the specific error the mandatory argument exists to prevent, so it must
    raise rather than default.
    """
    counter = SynOpsCounter()
    report = counter.report(n_predictions=0)
    with pytest.raises(ValueError, match="n_predictions"):
        report.per_prediction()


def test_gated_ticks_cost_nothing():
    """A branch that does not integrate must not accrue spikes or updates.

    This is the whole C1 mechanism. If a gated tick still counted, the multi-rate
    architecture would show no energy advantage no matter how sparse the input.
    """
    from sie.models.neurons import CubaLIF

    neuron = CubaLIF(16, {"threshold": 0.5})
    neuron.reset_state(4, torch.device("cpu"))
    neuron.reset_counters()

    drive = torch.ones(4, 16) * 10.0
    for _ in range(5):
        neuron(drive, active=False)
    assert neuron.n_spikes == 0
    assert neuron.n_neuron_updates == 0

    for _ in range(5):
        neuron(drive, active=True)
    assert neuron.n_spikes > 0
    assert neuron.n_neuron_updates == 5 * 4 * 16


def test_gated_ticks_cost_nothing_IN_THE_REPORTED_PATH():
    """The C1 saving must reach the number that gets published.

    ``test_gated_ticks_cost_nothing`` above checks the CubaLIF counter, and it
    passed for weeks while SynOpsCounter -- the thing script 06 actually reports
    -- derived neuron updates from tensor shapes and so charged the network for
    every tick a slow branch slept through. Two counters disagreed and the wrong
    one was published.

    So this asserts the property on the REPORTING path, not on the neuron.
    """
    import torch

    from sie.metrics.synops import SynOpsCounter
    from sie.models.snn_branches import SpikingBranch

    branch = SpikingBranch(n_inputs=8, hidden=[16, 8], neuron_cfg={"threshold": 0.5},
                           dropout=0.0, name="test")
    counter = SynOpsCounter()
    for i, spiking in enumerate(branch.spiking_layers):
        downstream = (branch.weight_layers[i + 1] if i + 1 < len(branch.weight_layers)
                      else branch.weight_layers[-1])
        counter.register(spiking, downstream, f"L{i}")

    n_ticks, active_ticks = 20, 4
    mask = torch.zeros(n_ticks, dtype=torch.bool)
    mask[::5] = True
    assert int(mask.sum()) == active_ticks

    spikes = torch.ones(2, 8, n_ticks)
    with counter:
        branch(spikes, arrival_mask=mask)

    report = counter.report(n_predictions=2)
    reported = report.total_neuron_updates
    ground_truth = sum(l.n_neuron_updates for l in branch.spiking_layers)
    if_ungated = sum(l.n_neurons for l in branch.spiking_layers) * n_ticks * 2

    assert reported == pytest.approx(ground_truth), (
        f"reported {reported} neuron updates, the neurons counted {ground_truth}"
    )
    assert reported < if_ungated, (
        f"gating produced no saving in the reported number "
        f"({reported} vs {if_ungated} ungated) -- C1 is invisible to the energy model"
    )
    # 4 of 20 ticks active: the saving should be close to 5x.
    assert reported == pytest.approx(if_ungated * active_ticks / n_ticks, rel=0.01)


def test_encoder_synops_are_not_silently_zero():
    """Input spikes hit the first weight layer with no spiking module upstream.

    No hook sees them, so they are absent from the counter's total unless the
    caller adds them explicitly -- and they are the LARGEST single term. A total
    that omits them understates synaptic cost by more than 2x while looking
    complete.
    """
    from sie.metrics.synops import encoder_synops

    trains = {"emg": torch.ones(4, 32, 10), "mag": torch.ones(4, 384, 10)}
    fanouts = {"emg": 256.0, "mag": 64.0}
    total = encoder_synops(trains, fanouts)

    expected = 4 * 32 * 10 * 256 + 4 * 384 * 10 * 64
    assert total == pytest.approx(expected)
    assert total > 0
