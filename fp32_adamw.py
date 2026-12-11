"""FP32 AdamW and EMA on the local FSDP2 parameter shards."""

from contextlib import contextmanager
import math
import os

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor


def local_tensor(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class FP32AdamW(torch.optim.Optimizer):
    def __init__(self, params, *, lr, weight_decay, ema_decay, betas=(0.9, 0.999),
                 eps=1e-8, chunk_size=1 << 20):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, betas=betas, eps=eps))
        self.chunk_size = chunk_size
        self.ema_decay = ema_decay
        self.offload_states = os.environ.get('FASTRENDER_OPTIMIZER_CPU_STATES') == '1'

    def rank_state_dict(self):
        return [self.state.get(param, {}) for group in self.param_groups for param in group["params"]]

    def load_rank_state_dict(self, states):
        names = {"exp_avg", "exp_avg_sq", "ema"}
        parameters = [p for group in self.param_groups for p in group["params"]]
        self.state.clear()
        for param, state in zip(parameters, states, strict=True):
            if not state:
                continue
            shard = local_tensor(param)
            if set(state) != names | {"step"} or type(state["step"]) is not int or state["step"] < 1:
                raise ValueError("Invalid optimizer state in checkpoint")
            restored = {"step": state["step"]}
            for name in names:
                tensor = state[name]
                if tensor.shape != shard.shape or tensor.dtype != torch.float32:
                    raise ValueError(f"Checkpoint AdamW shard is not matching FP32: {name}")
                restored[name] = tensor.to('cpu' if self.offload_states else shard.device)
            self.state[param] = restored

    @contextmanager
    def ema_parameters(self):
        backups = []
        with torch.no_grad():
            try:
                for group in self.param_groups:
                    for param in group["params"]:
                        state = self.state.get(param)
                        if state and "ema" in state:
                            shard = local_tensor(param)
                            backups.append((shard, shard.detach().to(device="cpu", copy=True)))
                            shard.copy_(state["ema"])
                yield
            finally:
                for shard, backup in backups:
                    shard.copy_(backup)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.dtype != torch.float32 or param.grad.dtype != torch.float32:
                    raise TypeError("FP32AdamW requires FP32 parameters and gradients")
                weights = local_tensor(param)
                gradient = local_tensor(param.grad)
                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(weights)
                    state["exp_avg_sq"] = torch.zeros_like(weights)
                else:
                    # These shards are used only for an optimizer update.
                    # Bring back one parameter's state at a time, retaining
                    # the same FP32 operators and update order on the GPU.
                    for name in ('exp_avg', 'exp_avg_sq', 'ema'):
                        if name in state:
                            state[name] = state[name].to(weights.device)
                state["step"] += 1
                step = state["step"]
                step_size = group["lr"] / (1.0 - beta1 ** step)
                scale = math.sqrt(1.0 - beta2 ** step)
                decay = 1.0 - group["lr"] * group["weight_decay"]

                tensors = (weights, gradient, state["exp_avg"], state["exp_avg_sq"])
                pieces = [tensor.view(-1).split(self.chunk_size) for tensor in tensors]
                for weight, grad, first, second in zip(*pieces, strict=True):
                    first.lerp_(grad, 1.0 - beta1)
                    second.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    denom = second.sqrt().div_(scale).add_(group["eps"])
                    weight.mul_(decay).addcdiv_(first, denom, value=-step_size)
                if "ema" in state:
                    state["ema"].lerp_(weights, 1.0 - self.ema_decay)
                else:
                    state["ema"] = weights.clone()
                if self.offload_states:
                    for name in ('exp_avg', 'exp_avg_sq', 'ema'):
                        state[name] = state[name].to('cpu')


@torch.no_grad()
def clip_sharded_grad_norm_(parameters, max_norm, device):
    """Compute one global norm over a one-dimensional mesh of disjoint shards."""
    gradients = [local_tensor(p.grad) for p in parameters if p.grad is not None]
    local_norms = [torch.linalg.vector_norm(g, dtype=torch.float32) for g in gradients if g.numel()]
    norm_sq = torch.stack(local_norms).square().sum() if local_norms else torch.zeros((), device=device)
    dist.all_reduce(norm_sq)
    norm = norm_sq.sqrt_()
    if not torch.isfinite(norm).item():
        raise RuntimeError("Non-finite DiT gradient norm")
    scale = (max_norm / (norm + 1e-6)).clamp_(max=1.0)
    for grad in gradients:
        grad.mul_(scale)
    return norm
