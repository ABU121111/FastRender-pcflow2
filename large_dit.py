"""Wan DiT sharding, checkpoints and the per-device CUDA memory budget."""

import os
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from forward_precision import denoiser_forward
from perceptual_decode import decode_for_loss
from perceptual_loss import DEFAULT_CACHE, RGBPerceptualLoss, select_frames, validate_pixel_config
from train_bridge import ProxyBridge
from training_recovery import training_state_path

GIB = 1024 ** 3


class WanDenoiser(nn.Module):
    """Keep DiffSynth's function-style Wan forward inside FSDP root hooks."""

    def __init__(self, dit, model_fn):
        super().__init__()
        self.dit = dit
        self.model_fn = model_fn

    def forward(self, inputs, timestep, context):
        return self.model_fn(
            dit=self.dit, latents=inputs, timestep=timestep, context=context,
            fuse_vae_embedding_in_latents=True, use_gradient_checkpointing=False,
        )


class LargeBridge(ProxyBridge):
    def __init__(self, cfg, device, *, mesh=None):
        self.compute_precision = cfg.get('compute_precision', 'fp32_replay')
        if self.compute_precision not in ('bf16', 'fp32_replay'):
            raise ValueError(f'Unknown compute precision: {self.compute_precision}')
        pixel = cfg.get("pixel_loss")
        self.pixel_weight = validate_pixel_config(pixel) if pixel is not None else 0.0
        super().__init__(cfg, device, use_lora=False)
        self.loss_components = {}
        if self.pixel_weight:
            self.pixel_frames = pixel.get("frames_per_video", 4)
            self.checkpoint_decoder = pixel.get("checkpoint_decoder", True)
            self.pixel_generator = torch.Generator(device=device).manual_seed(torch.initial_seed())
            self.rgb_loss = RGBPerceptualLoss(
                net=pixel.get("lpips_net", "vgg"),
                cache_dir=pixel.get("cache_dir", DEFAULT_CACHE),
                chunk_size=pixel.get("lpips_chunk_size", 1),
            ).to(device)
        dit = self.pipe.dit
        self.pipe.dit = None
        self.denoiser = WanDenoiser(dit, self.pipe.model_fn)
        if mesh is not None:
            dit.requires_grad_(True)
            if any(p.dtype != torch.float32 for p in dit.parameters()):
                raise TypeError("Expected FP32 Wan DiT parameters for sharding and backward")
            policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16 if self.compute_precision == 'bf16' else torch.float32,
                reduce_dtype=torch.float32,
            )
            for index, block in enumerate(dit.blocks):
                block = checkpoint_wrapper(block)
                dit.blocks[index] = fully_shard(block, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
            fully_shard(self.denoiser, mesh=mesh, mp_policy=policy, reshard_after_forward=True)

    def decoded_losses(self, latent, target_rgb, indices):
        # Wan's causal decoder needs all preceding latent tokens.
        required_tokens = 1 + (indices[-1].item() + 3) // 4
        rgb = decode_for_loss(
            self.pipe.vae, latent[:, :, :required_tokens], self.pipe.device,
            checkpoint_decoder=self.checkpoint_decoder,
        )
        rgb = rgb.index_select(2, indices)
        rgb = rgb.permute(0, 2, 1, 3, 4).flatten(0, 1)
        return torch.stack(self.rgb_loss(rgb, target_rgb))

    def training_loss(self, prediction, target, pairs):
        latent = super().training_loss(prediction, target, pairs)
        if not self.pixel_weight:
            return latent
        components = prediction.new_zeros(2)
        for index, pair in enumerate(pairs):
            indices = select_frames(
                len(pair["target"]), self.pixel_frames, device=prediction.device,
                generator=self.pixel_generator,
            )
            frames = [pair["target"][i] for i in indices.tolist()]
            gt = self.pipe.preprocess_video(
                frames, torch_dtype=torch.float32, device=self.pipe.device,
            )
            gt = gt.permute(0, 2, 1, 3, 4).flatten(0, 1).detach()
            # Recompute each video's decoder and LPIPS graph during backward.
            terms = checkpoint(
                self.decoded_losses, prediction[index:index + 1], gt, indices,
                use_reentrant=False,
            ) if prediction.requires_grad else self.decoded_losses(
                prediction[index:index + 1], gt, indices,
            )
            components = components + terms
        perceptual, spatial = (components / len(pairs)).unbind()
        weighted = self.pixel_weight * (perceptual + spatial)
        self.loss_components = {
            "latent_loss": latent.detach(), "lpips_loss": perceptual.detach(),
            "grad_loss": spatial.detach(), "pixel_weighted": weighted.detach(),
        }
        return latent + weighted

    def predict_velocity(self, inputs, timestep, context, checkpoint):
        return denoiser_forward(self.denoiser, inputs, timestep, context, precision=self.compute_precision)


def memory_budgets(device, limit_gib):
    total = torch.cuda.get_device_properties(device).total_memory / GIB
    limit_gib = float(os.environ.get('FASTRENDER_DEVICE_MEMORY_GIB', limit_gib))
    reserve_gib = float(os.environ.get('FASTRENDER_CUDA_RESERVE_GIB', 3))
    if not 0 < reserve_gib < limit_gib <= total:
        raise ValueError(f"Invalid memory budget {limit_gib} GiB for a {total:.2f} GiB GPU")
    return limit_gib, limit_gib - reserve_gib, total


def configure_memory_budget(device, limit_gib):
    numa_nodes = os.environ.get('FASTRENDER_GPU_NUMA_NODES')
    if numa_nodes and hasattr(os, 'sched_setaffinity'):
        local_rank = int(os.environ.get('LOCAL_RANK', device.index or 0))
        node = int(numa_nodes.split(',')[local_rank])
        cpu_text = Path(f'/sys/devices/system/node/node{node}/cpulist').read_text().strip()
        node_cpus = set()
        for span in cpu_text.split(','):
            bounds = list(map(int, span.split('-')))
            node_cpus.update(range(bounds[0], bounds[-1] + 1))
        selected = node_cpus & os.sched_getaffinity(0)
        if not selected:
            raise ValueError(f'No allowed CPU cores on GPU-local NUMA node {node}')
        os.sched_setaffinity(0, selected)
        print(f'GPU {local_rank} CPU affinity: NUMA node {node}, {len(selected)} cores', flush=True)
    # Leave explicit room for NCCL, CUDA contexts and allocations outside
    # PyTorch; the launcher's override changes storage limits only.
    device_gib, allocator_gib, total = memory_budgets(device, limit_gib)
    torch.cuda.set_per_process_memory_fraction(allocator_gib / total, device)
    print(f'CUDA memory budgets: device={device_gib:.2f} GiB, allocator={allocator_gib:.2f} GiB', flush=True)


def check_memory_budget(device, limit_gib):
    limit_gib, allocator_gib, _ = memory_budgets(device, limit_gib)
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    outside_allocator = max(0, total - free - reserved)
    measurements = torch.tensor([
        torch.cuda.max_memory_allocated(device) / GIB,
        torch.cuda.max_memory_reserved(device) / GIB,
        (torch.cuda.max_memory_reserved(device) + outside_allocator) / GIB,
    ], device=device, dtype=torch.float32)
    dist.all_reduce(measurements, op=dist.ReduceOp.MAX)
    allocated, max_reserved, estimated_device_used = measurements.tolist()
    if estimated_device_used > limit_gib:
        raise torch.OutOfMemoryError(
            f"Estimated per-GPU device use {estimated_device_used:.2f} GiB exceeded {limit_gib:.2f} GiB"
        )
    return {
        "gpu_peak_allocated_gib": allocated,
        "gpu_peak_reserved_gib": max_reserved,
        "gpu_estimated_peak_device_gib": estimated_device_used,
        "gpu_device_budget_gib": limit_gib,
        "gpu_allocator_budget_gib": allocator_gib,
    }


def save_dit(model, path, *, optimizer=None, training_state=None):
    path = Path(path)
    rank = dist.get_rank()
    name = [f".{path.name}-{uuid4().hex}.incomplete" if rank == 0 else None]
    dist.broadcast_object_list(name, src=0)
    staging = path.with_name(name[0])
    if rank == 0:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        staging.mkdir()
    dist.barrier()
    dcp.save({"dit": model.denoiser.dit.state_dict()}, checkpoint_id=staging)
    if training_state is not None:
        torch.save(training_state, training_state_path(staging, rank))
    if optimizer is not None and optimizer.ema_decay is not None:
        with optimizer.ema_parameters():
            dcp.save({"dit": model.denoiser.dit.state_dict()}, checkpoint_id=staging / "ema")
    dist.barrier()
    if rank == 0:
        os.rename(staging, path)
    dist.barrier()


def load_dit(model, path):
    path = Path(path)
    if not (path / ".metadata").is_file():
        raise FileNotFoundError(f"DiT checkpoint is incomplete or missing: {path}")
    state = {"dit": model.denoiser.dit.state_dict()}
    dcp.load(state, checkpoint_id=path)
    model.denoiser.dit.load_state_dict(state["dit"], strict=True)
