"""Training and evaluation loops shared by the SNN and the CNN baseline.

Both models are trained by the SAME loop with the same optimiser, schedule, early
stopping and seed. If they were trained by different code, an energy-per-accuracy
comparison would partly be a comparison of two training recipes, and the claim in
the research question is about architectures.
"""
from __future__ import annotations

import copy
import logging
import time

import numpy as np
import torch
import torch.nn as nn

from ..metrics.regression import regression_report

log = logging.getLogger(__name__)


def build_optimiser(model, cfg: dict):
    train_cfg = cfg.get("train", cfg)
    name = str(train_cfg.get("optimizer", "adam")).lower()
    lr = float(train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                               weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name!r}")


def spike_rate_penalty(model, target_rate: float) -> torch.Tensor:
    """Penalise deviation from a target activity level.

    This is the knob that trades accuracy for energy directly, which is exactly
    why it must be SWEPT and reported as a frontier rather than fixed at one value
    and quoted as a result. A single point on that curve can be chosen to make
    either architecture look better.
    """
    counts, totals = 0.0, 0.0
    for module in model.modules():
        if hasattr(module, "n_spikes") and hasattr(module, "n_neuron_updates"):
            counts += module.n_spikes
            totals += max(module.n_neuron_updates, 1)
    if totals == 0:
        return torch.zeros(())
    observed = counts / totals
    return torch.tensor((observed - target_rate) ** 2, dtype=torch.float32)


def run_epoch(model, loader, optimiser, criterion, device, *, train: bool,
              grad_clip: float = 0.0, is_snn: bool = False,
              arrival_masks=None, rate_penalty: float = 0.0,
              target_rate: float = 0.05):
    model.train(train)
    losses, predictions, targets = [], [], []

    for batch in loader:
        inputs, target, _ = batch
        target = target.to(device)
        if isinstance(inputs, dict):
            inputs = {k: v.to(device) for k, v in inputs.items()}
        else:
            inputs = inputs.to(device)

        with torch.set_grad_enabled(train):
            output = model(inputs, arrival_masks) if is_snn and arrival_masks is not None \
                else model(inputs)
            loss = criterion(output, target)
            if train and is_snn and rate_penalty > 0:
                loss = loss + rate_penalty * spike_rate_penalty(model, target_rate).to(device)

        if train:
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip and grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimiser.step()

        losses.append(float(loss.detach().cpu()))
        predictions.append(output.detach().cpu().numpy())
        targets.append(target.detach().cpu().numpy())

    y_pred = np.concatenate(predictions, axis=0)
    y_true = np.concatenate(targets, axis=0)
    report = regression_report(y_true, y_pred)
    report["loss"] = float(np.mean(losses))
    return report, y_true, y_pred


def fit(model, train_loader, val_loader, cfg: dict, *, device: str = "cpu",
        is_snn: bool = False, arrival_masks=None, tag: str = "model"):
    """Train with early stopping on validation mean R^2. Returns (model, history)."""
    train_cfg = cfg.get("train", cfg)
    torch.manual_seed(int(train_cfg.get("seed", 0)))

    device = torch.device(device)
    model = model.to(device)
    optimiser = build_optimiser(model, cfg)
    epochs = int(train_cfg.get("epochs", 30))
    criterion = nn.MSELoss()

    scheduler = None
    if str(train_cfg.get("lr_schedule", "")).lower() == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    patience = int(train_cfg.get("early_stopping_patience", 10))
    best_score, best_state, bad_epochs = -np.inf, None, 0
    history = []

    for epoch in range(epochs):
        started = time.time()
        train_report, *_ = run_epoch(
            model, train_loader, optimiser, criterion, device, train=True,
            grad_clip=float(train_cfg.get("grad_clip", 0.0)), is_snn=is_snn,
            arrival_masks=arrival_masks,
            rate_penalty=float(train_cfg.get("spike_rate_penalty", 0.0)),
            target_rate=float(train_cfg.get("target_spike_rate", 0.05)))
        val_report, *_ = run_epoch(
            model, val_loader, optimiser, criterion, device, train=False,
            is_snn=is_snn, arrival_masks=arrival_masks)

        if scheduler is not None:
            scheduler.step()

        score = val_report["mean_r2_active_dofs"]
        history.append({"epoch": epoch, "train": train_report, "val": val_report,
                        "seconds": time.time() - started})
        log.info("  [%s] epoch %2d  train loss %.4f  val R2 %.4f  (%.1fs)",
                 tag, epoch, train_report["loss"], score, time.time() - started)

        if np.isfinite(score) and score > best_score:
            best_score, bad_epochs = score, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log.info("  [%s] early stop at epoch %d (best val R2 %.4f)",
                         tag, epoch, best_score)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"history": history, "best_val_r2": float(best_score)}
