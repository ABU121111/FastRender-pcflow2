"""BF16 forward values with FP32 DiT replay and backward."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint


def forward_autocast(device):
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, cache_enabled=False)


def configure_fp32_math():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False


def denoiser_forward(run, inputs, timestep, context, *, precision='fp32_replay'):
    if precision == 'bf16':
        # Ordinary BF16 training: block checkpoints replay under the same
        # autocast context; no extra whole-network FP32 forward is needed.
        with forward_autocast(inputs.device):
            return run(inputs, timestep, context).float()
    if precision != 'fp32_replay':
        raise ValueError(f'Unknown DiT compute precision: {precision}')
    device_type = inputs.device.type

    def compute(x, time, text):
        # Reentrant checkpoint runs the original forward with gradients disabled.
        # Its backward calls the same model again with gradients enabled.
        if torch.is_grad_enabled():
            with torch.autocast(device_type=device_type, enabled=False):
                return run(x, time, text).float()
        with forward_autocast(x.device):
            return run(x, time, text).float()

    if torch.is_grad_enabled():
        # The conditioning encoders are frozen, so provide a grad input for
        # reentrant checkpoint even when the incoming latent is detached.
        if not inputs.requires_grad:
            inputs = inputs.detach().requires_grad_()
        return checkpoint(compute, inputs, timestep, context, use_reentrant=True)
    return compute(inputs, timestep, context)


class WanSDPAttention(nn.Module):
    """Use fused attention at native video length, including during FP32 replay."""

    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads

    def forward(self, q, k, v):
        bf16 = torch.is_autocast_enabled(q.device.type)
        dtype = torch.bfloat16 if bf16 else torch.float32
        q, k, v = (
            x.to(dtype).unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
            for x in (q, k, v)
        )
        if q.is_cuda:
            backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION] if bf16 else [
                SDPBackend.EFFICIENT_ATTENTION,
            ]
            with sdpa_kernel(backends):
                output = F.scaled_dot_product_attention(q, k, v)
        else:
            output = F.scaled_dot_product_attention(q, k, v)
        return output.transpose(1, 2).flatten(2)
