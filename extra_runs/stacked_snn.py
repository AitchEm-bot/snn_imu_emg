"""Train and run many same-sized spiking networks at once.

scripts/03_train_snn.py trains one network and steps through 222 ticks in Python,
so nearly all its time is overhead. Here the weights of many networks (say, 12
people x 3 seeds) are stacked along a first axis and every matrix product covers
all of them and all ticks. The neuron equations, surrogate gradient, starting
weights, optimiser, schedule, clipping and early stopping are the ones in src/sie;
tests/test_extra_runs.py checks each against that code. Two things differ: the
order of the training windows and the dropout masks are drawn from a different
random stream, so a rerun is a new sample of the same experiment, not a copy.

Tensors are [model, tick, window, unit]. A branch only sees the ticks on which its
sensor delivered a sample, which is what gating a neuron amounts to.
"""
from __future__ import annotations

import copy
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sie.models.snn_model import MultiRateSNN                # noqa: E402

THRESHOLD, KEEP_C, KEEP_V = 1.25, 1.0 - 0.25, 1.0 - 0.03
_KERNEL = """
#define EACH_NEURON \\
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x; \\
    if (j >= (long long)row * models) return; \\
    long long first = (j / row) * row * ticks + j % row;
extern "C" __global__ void lif_forward(const float* in, float* volt, float* spike,
                                       int row, int ticks, int models) {
    EACH_NEURON
    float c = 0.f, v = 0.f;
    for (int t = 0; t < ticks; t++) {
        long long k = first + (long long)t * row;
        c = KEEP_C * c + in[k];
        v = KEEP_V * v + c;
        volt[k] = v;
        if (v >= THRESHOLD) { spike[k] = 1.f; v = 0.f; } else spike[k] = 0.f;
    }
}
extern "C" __global__ void lif_backward(const float* gs, const float* volt, float* gin,
                                        int row, int ticks, int models) {
    EACH_NEURON
    float gc = 0.f, gv = 0.f;
    for (int t = ticks - 1; t >= 0; t--) {
        long long k = first + (long long)t * row;
        float v = volt[k], d = 1.f + fabsf(v - THRESHOLD);
        gv = gs[k] / (d * d) + (v >= THRESHOLD ? 0.f : KEEP_V * gv);
        gc = gv + KEEP_C * gc;
        gin[k] = gc;
    }
}
"""
_KERNEL = f"#define KEEP_C {KEEP_C}f\n#define KEEP_V {KEEP_V}f\n#define THRESHOLD {THRESHOLD}f\n" + _KERNEL
_kernels: dict | None = None


def _load_kernels() -> dict:
    """Compile the two loops for the GPU, or fall back to plain PyTorch."""
    global _kernels
    if _kernels is None:
        _kernels = {}
        if torch.cuda.is_available() and not os.environ.get("SIE_NO_KERNEL"):
            try:                                  # a private PyTorch function: never rely on it
                os.environ.setdefault("CUDA_HOME", str(ROOT))   # it insists; nothing is read there
                found = {n: torch.cuda._compile_kernel(_KERNEL, n)
                         for n in ("lif_forward", "lif_backward")}
                x = torch.randn(2, 40, 3, 5, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
                same = []
                for loop, name, args in ((_forward_loop, "lif_forward", (x,)),
                                         (_backward_loop, "lif_backward", (x, x.roll(1) * 2))):
                    want, got = loop(*args), _run(found[name], *args, n_out=2 if len(args) == 1 else 1)
                    same += [torch.allclose(a, b, atol=1e-4, rtol=1e-4)
                             for a, b in zip(want if len(args) == 1 else (want,), got)]
                if all(same):
                    _kernels = found
            except Exception as err:              # noqa: BLE001 -- any failure means "use the loop"
                print(f"note: no compiled neuron loop ({type(err).__name__}: {err}); using plain PyTorch")
    return _kernels


def _run(kernel, *inputs, n_out):
    x = inputs[0]
    outs = [torch.empty_like(x) for _ in range(n_out)]
    row, ticks, models = x.shape[2] * x.shape[3], x.shape[1], x.shape[0]
    kernel(grid=((row * models + 255) // 256, 1, 1), block=(256, 1, 1),
           args=[*inputs, *outs, row, ticks, models])
    return outs


def _forward_loop(current):
    c = v = torch.zeros_like(current[:, 0])
    volts, spikes = [], []
    for t in range(current.shape[1]):
        c = KEEP_C * c + current[:, t]
        v = KEEP_V * v + c
        s = (v >= THRESHOLD).to(v.dtype)
        volts.append(v)
        spikes.append(s)
        v = v * (1.0 - s)
    return torch.stack(volts, 1), torch.stack(spikes, 1)


def _backward_loop(grad, volt):
    surrogate = 1.0 / (1.0 + (volt - THRESHOLD).abs()) ** 2
    silent = (volt < THRESHOLD).to(volt.dtype)
    gc = gv = torch.zeros_like(grad[:, 0])
    out = [None] * grad.shape[1]
    for t in reversed(range(grad.shape[1])):
        gv = grad[:, t] * surrogate[:, t] + KEEP_V * silent[:, t] * gv
        gc = gv + KEEP_C * gc
        out[t] = gc
    return torch.stack(out, 1)


class LIF(torch.autograd.Function):
    """A CUBA-LIF layer over all ticks: input current in, spikes out."""

    @staticmethod
    def forward(ctx, current):
        current = current.contiguous()
        k = _load_kernels() if current.is_cuda else {}
        volt, spikes = _run(k["lif_forward"], current, n_out=2) if k else _forward_loop(current)
        ctx.save_for_backward(volt)
        return spikes

    @staticmethod
    def backward(ctx, grad):
        volt, = ctx.saved_tensors
        grad = grad.contiguous()
        k = _load_kernels() if grad.is_cuda else {}
        return _run(k["lif_backward"], grad, volt, n_out=1)[0] if k else _backward_loop(grad, volt)


class StackedSNN:
    """Same-shaped MultiRateSNNs with their weights stacked: params[name][model]."""

    def __init__(self, models: list[MultiRateSNN], ticks: dict, n_ticks: int, device):
        ref = models[0]
        for layer in [s for b in ref.branches.values() for s in b.spiking_layers] + list(ref.fusion.spiking_layers):
            if (layer.threshold, layer.current_decay, layer.voltage_decay, layer.tau_grad,
                    layer.scale_grad) != (THRESHOLD, 0.25, 0.03, 1.0, 1.0):
                raise ValueError("the neuron constants differ from the ones compiled here")
        if ref.fusion.mode != "concat" or ref.fusion.branch_dropout or not ref.regression:
            raise ValueError("only the concat-fusion regression network is supported")
        self.device, self.n_ticks = torch.device(device), int(n_ticks)
        self.names = ref.branch_names
        self.depth = {n: len(ref.branches[n].weight_layers) for n in self.names}
        self.fusion_depth = len(ref.fusion.weight_layers)
        self.drop = {n: float(ref.branches[n].dropouts[0].p) for n in self.names}
        self.fusion_drop = float(ref.fusion.dropouts[0].p)
        self.ticks = {n: torch.as_tensor(ticks[n], device=self.device) for n in self.names}
        states = [m.state_dict() for m in models]
        self.params = {k: torch.stack([s[k] for s in states]).to(self.device).requires_grad_()
                       for k in states[0]}
        # The readout is a leaky sum over ticks, averaged over the last few. Written
        # out, each tick has one fixed weight; ticks in the warm-up have none.
        used = self.n_ticks - ref.warmup_ticks
        keep, last = 1.0 - ref.readout.voltage_decay, ref.readout.average_last
        alpha = [sum(keep ** (u - t) for u in range(used - last, used) if u >= t) / last for t in range(used)]
        self.alpha = torch.tensor([0.0] * ref.warmup_ticks + alpha, device=self.device, dtype=torch.float32)

    def forward(self, spikes: dict, dropout: bool = False, counts: dict | None = None):
        """``spikes[name]`` is [model, arriving tick, window, unit]. Returns [model, window, output]."""
        def layer(x, weight, p, name):
            m, t, b, u = x.shape
            x = LIF.apply(torch.bmm(x.reshape(m, t * b, u), weight.transpose(1, 2)).view(m, t, b, -1))
            if counts is not None:
                counts[name] = counts.get(name, 0) + x.sum((1, 2, 3), dtype=torch.float64)
            return x * (torch.rand_like(x) >= p) / (1.0 - p) if dropout and p > 0 else x

        outs = []
        for n in self.names:
            x = spikes[n]
            if counts is not None:
                counts[f"input.{n}"] = counts.get(f"input.{n}", 0) + x.sum((1, 2, 3), dtype=torch.float64)
            for i in range(self.depth[n]):
                x = layer(x, self.params[f"branches.{n}.weight_layers.{i}.weight"], self.drop[n], f"branch.{n}.L{i}")
            if len(self.ticks[n]) < self.n_ticks:
                x = x.new_zeros(x.shape[0], self.n_ticks, *x.shape[2:]).index_copy(1, self.ticks[n], x)
            outs.append(x)
        x = torch.cat(outs, -1)
        for i in range(self.fusion_depth):
            x = layer(x, self.params[f"fusion.weight_layers.{i}.weight"], self.fusion_drop, f"fusion.L{i}")
        summed = torch.einsum("t,mtbu->mbu", self.alpha, x)
        return (torch.bmm(summed, self.params["readout.weights.weight"].transpose(1, 2))
                + self.params["readout.weights.bias"][:, None] * self.alpha.sum())

    def state_dict(self, i: int, params: dict | None = None) -> dict:
        return {k: v[i].detach().cpu().clone() for k, v in (params or self.params).items()}


def gather(store: dict, index: torch.Tensor) -> dict:
    """store[name] is [window, tick, unit] in bytes; index is [model, window]."""
    return {n: x[index].permute(0, 2, 1, 3).float() for n, x in store.items()}


def active_mean_r2(y, pred):
    """regression_report's mean_r2_active_dofs for every model: [model, window, joint] -> [model]."""
    y, pred = y.double(), pred.double()
    total = ((y - y.mean(1, keepdim=True)) ** 2).sum(1)
    r2 = torch.where(total > 0, 1.0 - ((y - pred) ** 2).sum(1) / total, torch.nan)
    var = total / y.shape[1]
    return torch.where(var > 0.01 * var.mean(1, keepdim=True), r2, torch.nan).nanmean(1)


def train(net: StackedSNN, data: dict, seeds: list[int], cfg: dict, *, checkpoint: Path | None = None,
          say=print, stop_after: int | None = None) -> dict:
    """Train every model in ``net`` on its own windows, with its own early stopping.

    ``data``: x / y (all people's training windows in one tensor), first (where each
    model's windows start), n (how many each has), val_x / val_y / val_first / val_n.
    Returns the best weights, their validation scores and the curves.
    """
    epochs, batch, lr0 = int(cfg["epochs"]), int(cfg["batch_size"]), float(cfg["lr"])
    decay, clip, patience = float(cfg["weight_decay"]), float(cfg["grad_clip"]), int(cfg["early_stopping_patience"])
    if cfg["optimizer"] != "adam" or cfg["lr_schedule"] != "cosine":
        raise ValueError("only Adam with a cosine schedule is supported")
    dev, n_models, steps = net.device, len(seeds), data["n"] // batch
    first, val_first = (torch.tensor(data[k], device=dev)[:, None] for k in ("first", "val_first"))
    zeros = {k: torch.zeros_like(v, requires_grad=False) for k, v in net.params.items()}
    s = {"epoch": 0, "ids": list(range(n_models)), "p": net.params, "m": zeros,
         "v": {k: z.clone() for k, z in zeros.items()},
         "best": {k: v.detach().clone() for k, v in net.params.items()},
         "score": [-math.inf] * n_models, "bad": [0] * n_models,
         "history": [[] for _ in range(n_models)], "seconds": 0.0}
    if checkpoint and checkpoint.exists() and checkpoint.stat().st_size:
        s = torch.load(checkpoint, map_location=dev, weights_only=False)
        say(f"    resumed at epoch {s['epoch']}, {len(s['ids'])} of {n_models} still training")
    val_index = torch.arange(data["val_n"], device=dev)
    saved = time.time()
    while s["epoch"] < epochs and s["ids"]:
        started, e, ids = time.time(), s["epoch"], s["ids"]
        net.params = {k: v.detach().requires_grad_() for k, v in s["p"].items()}
        lr = 0.5 * lr0 * (1.0 + math.cos(math.pi * e / epochs))
        # Drawn afresh from (seed, epoch), so a resumed run continues exactly as it would have.
        orders = torch.stack([torch.randperm(data["n"], generator=torch.Generator().manual_seed(seeds[i] * 1000 + e))
                              for i in ids]).to(dev)
        torch.manual_seed(seeds[0] * 1000 + e)
        losses = 0.0
        for step in range(steps):
            index = first[ids] + orders[:, step * batch:(step + 1) * batch]
            loss = ((net.forward(gather(data["x"], index), dropout=True) - data["y"][index]) ** 2).mean((1, 2))
            grads = dict(zip(net.params, torch.autograd.grad(loss.sum(), list(net.params.values()))))
            losses = losses + loss.detach()
            with torch.no_grad():                 # one Adam step per model, as torch.optim.Adam does it
                norm = torch.stack([g.flatten(1).norm(dim=1) for g in grads.values()]).norm(dim=0)
                scale = (clip / (norm + 1e-6)).clamp(max=1.0) if clip > 0 else torch.ones_like(norm)
                t = e * steps + step + 1
                for k, p in net.params.items():
                    g = grads[k] * scale.view(-1, *[1] * (p.dim() - 1)) + decay * p
                    s["m"][k].lerp_(g, 0.1)
                    s["v"][k].mul_(0.999).addcmul_(g, g, value=0.001)
                    p.addcdiv_(s["m"][k], (s["v"][k] / (1 - 0.999 ** t)).sqrt_().add_(1e-8), value=-lr / (1 - 0.9 ** t))
        losses = (losses / steps).tolist()
        if not all(map(math.isfinite, losses)):
            raise RuntimeError(f"non-finite training loss at epoch {e}: {losses}")
        with torch.no_grad():
            preds = [net.forward(gather(data["val_x"], val_first[ids] + part)) for part in val_index.split(128)]
            truth = data["val_y"][val_first[ids] + val_index]
            scores = active_mean_r2(truth, torch.cat(preds, 1)).tolist()
        s["p"] = {k: v.detach() for k, v in net.params.items()}
        going = []
        for row, (i, loss, score) in enumerate(zip(ids, losses, scores)):
            s["history"][i].append((round(loss, 5), round(score, 5)))
            if math.isfinite(score) and score > s["score"][i]:
                s["score"][i], s["bad"][i] = score, 0
                for k in s["best"]:
                    s["best"][k][i] = s["p"][k][row]
            else:
                s["bad"][i] += 1
            if s["bad"][i] < patience:
                going.append(row)
        s["seconds"] += time.time() - started
        s["epoch"] = e + 1
        if len(going) < len(ids):                 # stopped networks leave the stack
            rows = torch.tensor(going, device=dev, dtype=torch.long)
            s["ids"] = [ids[r] for r in going]
            for part in ("p", "m", "v"):
                s[part] = {k: v[rows] for k, v in s[part].items()}
        say(f"    epoch {e:3d}  loss {np.mean(losses):.4f}  val R2 {np.mean(scores):.4f}  "
            f"{len(s['ids']):2d} training  ({time.time() - started:.1f}s)")
        if checkpoint and (time.time() - saved > 60 or s["epoch"] == stop_after):
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(s, tmp)
            os.replace(tmp, checkpoint)
            saved = time.time()
        if s["epoch"] == stop_after:
            break
    return s


@torch.no_grad()
def predict(net: StackedSNN, x: dict, *, count: bool = False, batch: int = 256):
    """Every model in ``net`` on the same windows. Returns [model, window, joint] and the spike totals."""
    n = len(next(iter(x.values())))
    m, counts, out = len(next(iter(net.params.values()))), {} if count else None, []
    for i in range(0, n, batch):
        part = {k: v[i:i + batch].to(net.device).permute(1, 0, 2).float().expand(m, -1, -1, -1) for k, v in x.items()}
        out.append(net.forward(part, counts=counts).float().cpu())
    return torch.cat(out, 1).numpy(), {k: v.cpu().numpy() for k, v in (counts or {}).items()}


def build_model(cfg: dict, seed: int) -> MultiRateSNN:
    """The original network with the original starting weights for this seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    return MultiRateSNN(copy.deepcopy(cfg))


if __name__ == "__main__":
    # A quick look before a long run. Without the compiled loop the spiking networks
    # train about 20 times slower (measured on an RTX 4060: 23 against 496 ms a step).
    if not torch.cuda.is_available():
        print("No GPU: the spiking networks will train on the CPU, very slowly.")
    elif _load_kernels():
        print("Compiled neuron loop: works on this GPU.")
    else:
        raise SystemExit("The compiled neuron loop does NOT work with this PyTorch, so the spiking networks would take about "
                         "20 times longer. Try: pip install torch==2.13.0, then restart the session and run all cells again.")
