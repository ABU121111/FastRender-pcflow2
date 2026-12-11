"""Differentiable, multiscale internal features from the frozen Wan 2.2 VAE.

Extraction follows PCFlow's mid/three-upsample/output design. Decoder execution
follows DiffSynth's Decoder3d_38, preserving the causal cache at every layer.
The temporal-window extension detaches only the prefix before the window.
Caches INSIDE the supervised window retain their full autograd connection.
"""
from __future__ import annotations

import torch
import os
from functools import wraps
from torch.utils.checkpoint import checkpoint
from diffsynth.models.wan_video_vae import (
    CACHE_T, CausalConv3d, Decoder3d_38, ResidualBlock, count_conv3d, unpatchify,
)

from pcflow_losses import (
    FEATURE_KEYS, DEFAULT_FEATURE_WEIGHTS,
    normalize_feature, normalized_layer_weights, temporal_feature_weights,
)


def scaled_chunk(vae, chunk):
    mean, inverse_std = (s.to(device=chunk.device, dtype=chunk.dtype) for s in vae.scale)
    return chunk / inverse_std.view(1, -1, 1, 1, 1) + mean.view(1, -1, 1, 1, 1)


def offload_saved_activations(vae):
    """Offload activations while retaining already-resident frozen weights.

    Generic save_on_cpu also recopies frozen convolution weights and tensors
    that are already on the CPU. Neither copy is needed for this frozen VAE.
    CPU causal states are immutable after they are handed to checkpoint.
    """
    frozen = {value.untyped_storage().data_ptr()
              for value in (*vae.parameters(), *vae.buffers())
              if value.is_cuda and not value.requires_grad and value.numel()}

    def pack(value):
        if not value.is_cuda or value.untyped_storage().data_ptr() in frozen:
            return value.device, value.detach()
        saved = torch.empty(value.size(), dtype=value.dtype, layout=value.layout,
                            device='cpu', pin_memory=True)
        saved.copy_(value.detach())
        return value.device, saved

    def unpack(record):
        device, value = record
        return value.to(device, non_blocking=value.is_pinned())

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def tune_decoder_forward(function):
    @wraps(function)
    def run(*args, **kwargs):
        vae, chunk = args[:2]
        bf16 = next(vae.parameters()).dtype == torch.bfloat16
        with torch.autocast(device_type=chunk.device.type, dtype=torch.bfloat16,
                            enabled=bf16, cache_enabled=False):
            return tuned(*args, **kwargs)

    def tuned(*args, **kwargs):
        if os.environ.get('FASTRENDER_CUDNN_FORWARD_TUNE') != '1':
            return function(*args, **kwargs)
        # Scope algorithm tuning to FP32 decoder graphs. Encoder/DiT BF16
        # forwards retain their existing flags; TF32 stays disabled.
        with torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled, benchmark=True, benchmark_limit=6,
            deterministic=torch.backends.cudnn.deterministic, allow_tf32=False,
        ):
            return function(*args, **kwargs)
    return run


@tune_decoder_forward
def decode_feature_chunk(vae, chunk, previous_cache, *, first_chunk):
    """Return native features and local caches, with no hooks or shared state."""
    model = vae.model
    decoder = model.decoder
    if not isinstance(decoder, Decoder3d_38) or len(decoder.upsamples) != 4:
        raise TypeError("Internal LCPL currently supports the configured Wan 2.2 VAE (Decoder3d_38)")
    cache = list(previous_cache)
    pointer = [0]
    x = model.conv2(scaled_chunk(vae, chunk))

    def cached_conv(layer, value):
        idx = pointer[0]
        saved = value[:, :, -CACHE_T:].clone()
        if saved.shape[2] < 2 and cache[idx] is not None:
            saved = torch.cat((cache[idx][:, :, -1:].to(saved.device), saved), dim=2)
        result = layer(value, cache[idx])
        cache[idx] = saved
        pointer[0] += 1
        return result

    x = cached_conv(decoder.conv1, x)
    for layer in decoder.middle:
        if isinstance(layer, ResidualBlock):
            x, cache, pointer = layer(x, cache, pointer)
        else:
            x = layer(x)
    features = [x]
    for index, layer in enumerate(decoder.upsamples):
        x, cache, pointer = layer(x, cache, pointer, first_chunk)
        if index < 3:  # exactly the three blocks that increase resolution
            features.append(x)
    for layer in decoder.head:
        x = cached_conv(layer, x) if isinstance(layer, CausalConv3d) else layer(x)
    # Actual RGB output, before any clamp. Patch channels are not RGB channels.
    features.append(unpatchify(x, patch_size=2))
    return tuple(features), tuple(cache)


def _internal_decoder_loss(vae, prediction, teacher, real_frames, *, start, end,
                          layer_weights=DEFAULT_FEATURE_WEIGHTS, checkpoint_chunks=True):
    """Mean LCPL over a causal video window, returning raw per-layer errors.

    The teacher branch is frozen/no-grad. Prediction still backpropagates
    through the frozen VAE into the DiT. Each student chunk is checkpointed so its
    high-resolution feature maps need not be retained between backward calls.
    """
    if prediction.shape != teacher.shape or prediction.ndim != 5 or prediction.shape[0] != 1:
        raise ValueError("Decode one matching video pair at a time")
    latent_frames = prediction.shape[2]
    if not 0 <= start < end <= latent_frames or not 0 <= (1 + 4 * (latent_frames - 1)) - real_frames <= 3:
        raise ValueError("Invalid feature window or real-frame count")
    if any(p.requires_grad for p in vae.parameters()):
        raise ValueError("The internal perceptual decoder must be frozen")
    weights = normalized_layer_weights(layer_weights)
    cache_count = count_conv3d(vae.model.decoder)
    pred_cache = (None,) * cache_count
    teacher_cache = (None,) * cache_count
    teacher = teacher.detach()

    def offload_cache(values):
        # Copies retain the prediction cache's autograd links. Wan's causal
        # convolutions move each cache back to the active device when needed.
        # Keep only the currently decoded chunk's caches on the GPU.
        return tuple(value.to("cpu") if isinstance(value, torch.Tensor) else value
                     for value in values)
    # t=0 is the identical fixed anchor. Treat it as prefix even if start=0.
    active_start = max(start, 1)
    for index in range(active_start):
        with torch.no_grad():
            # The prefix has no gradient graph. Keep only its latest causal
            # state resident instead of round-tripping every layer at every
            # latent chunk through host memory. The supervised window below
            # still uses the existing FP32 activation/checkpoint offload.
            prefix_features, pred_cache = decode_feature_chunk(vae, prediction[:, :, index:index+1].detach(), pred_cache, first_chunk=index == 0)
            del prefix_features
            prefix_features, teacher_cache = decode_feature_chunk(vae, teacher[:, :, index:index+1], teacher_cache, first_chunk=index == 0)
            del prefix_features
    if end <= active_start:
        raise ValueError("Window contains no trainable video frame")
    sums = prediction.new_zeros(len(FEATURE_KEYS), dtype=torch.float32)
    coverage = 0
    for index in range(active_start, end):
        # Frozen teacher values do not belong in a replayed student graph.
        # Compute and normalize them once, then retain exact FP32 values on
        # the host for the initial loss and the student-only backward replay.
        with torch.no_grad():
            targets, next_ref = decode_feature_chunk(
                vae, teacher[:, :, index:index+1], teacher_cache, first_chunk=False)
            teacher_cache = offload_cache(next_ref)
            normalized_targets = tuple(normalize_feature(value).cpu() for value in targets)
            del targets, next_ref
        # Bind index: backward recomputation happens after this loop advances.
        def compute_chunk(pred, *caches, index=index, targets=normalized_targets):
            outputs, next_pred = decode_feature_chunk(vae, pred, caches, first_chunk=False)
            errors = []
            for student_feature, teacher_feature in zip(outputs, targets, strict=True):
                temporal = temporal_feature_weights(index, student_feature.shape[2], real_frames, device=pred.device)
                frame_error = (normalize_feature(student_feature) - teacher_feature.to(pred.device)).square().mean((1, 3, 4))
                errors.append((frame_error * temporal[None]).sum())
            return (torch.stack(errors), *next_pred)

        def joint_chunk(*values, compute=compute_chunk):
            # Reentrant replay rebuilds one chunk's graph under this context,
            # so its FP32 decoder activations are saved on the CPU as well.
            with offload_saved_activations(vae):
                return compute(*values)

        args = (prediction[:, :, index:index+1], *pred_cache)
        if checkpoint_chunks and torch.is_grad_enabled() and prediction.requires_grad:
            result = checkpoint(joint_chunk, *args, use_reentrant=True)
        else:
            result = joint_chunk(*args)
        sums = sums + result[0]
        pred_cache = offload_cache(result[1:1+cache_count])
        del result, args, normalized_targets
        coverage += max(0, min(4, real_frames - (4 * index - 3)))
    if coverage <= 0:
        raise ValueError("Window contains no real RGB frames")
    layer_losses = sums / coverage
    total = (layer_losses * layer_losses.new_tensor(weights)).sum()
    return total, layer_losses, coverage


def internal_decoder_loss(vae, prediction, teacher, real_frames, *, start, end,
                          layer_weights=DEFAULT_FEATURE_WEIGHTS, checkpoint_chunks=True):
    """Compute the unchanged LCPL with causal caches stored in host memory.

    Save checkpoint inputs on the CPU as well: returning CPU caches alone does
    not move tensors already saved by autograd. No cache is detached inside the
    supervised window, and all decoder/loss operators retain their FP32 dtype.
    """
    with offload_saved_activations(vae):
        return _internal_decoder_loss(
            vae, prediction, teacher, real_frames, start=start, end=end,
            layer_weights=layer_weights, checkpoint_chunks=checkpoint_chunks,
        )
