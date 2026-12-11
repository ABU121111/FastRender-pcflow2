"""Bound decoder graphs while keeping the optimizer's global batch unchanged."""

from contextlib import nullcontext
import json
import os
import time

import torch
import torch.distributed as dist


def log_phase(phase, **fields):
    if os.environ.get("FASTRENDER_PHASE_LOG") != "1":
        return
    record = {
        "phase": phase,
        "rank": dist.get_rank() if dist.is_initialized() else 0,
        "unix_time": time.time(),
        **fields,
    }
    if torch.cuda.is_initialized():
        record.update(
            allocated_gib=round(torch.cuda.memory_allocated() / 1024**3, 3),
            reserved_gib=round(torch.cuda.memory_reserved() / 1024**3, 3),
        )
    print("TRAIN_PHASE " + json.dumps(record), flush=True)


def backward_training_batch(model, pairs, accelerator, *, loss_micro_batch_size):
    if isinstance(loss_micro_batch_size, bool) or not isinstance(loss_micro_batch_size, int) or loss_micro_batch_size < 1:
        raise ValueError("loss_micro_batch_size must be a positive integer")
    if not pairs:
        raise ValueError("Cannot optimize an empty batch")
    sampler = getattr(model, "sample_training_progress", None)
    shared_progress = sampler() if sampler is not None else None
    if sampler is None and loss_micro_batch_size < len(pairs) and getattr(model, "endpoint_probability", 1.0) != 1.0:
        raise ValueError("Split loss batches require fixed progress=0")
    records = []
    component_sums = {}
    session_factory = getattr(model, "conditioning_session", None)
    scheduled = (os.environ.get('FASTRENDER_SCHEDULE_LATENTS') == '1'
                 and hasattr(model, 'encode_training_pair'))
    if scheduled:
        from training_schedule import schedule_encoded_pairs
        if loss_micro_batch_size != 1 or shared_progress is None:
            raise ValueError('Latent scheduling requires one-video PCFlow forwards')
        if any(isinstance(module, torch.nn.Dropout) and module.training and module.p
               for module in model.denoiser.modules()):
            raise ValueError('Cannot permute stochastic denoiser operations')
        encoded_started = time.monotonic()
        log_phase('encode_schedule_begin', videos=len(pairs), progress=shared_progress)
        with session_factory(pairs, loss_micro_batch_size=loss_micro_batch_size):
            encoded = [model.encode_training_pair(pair) for pair in pairs]
        pairs = schedule_encoded_pairs(encoded, [len(pair['target']) for pair in pairs],
                                       shared_progress, model.loss_options, model.feature_generator)
        del encoded
        log_phase('encode_schedule_end', elapsed_s=round(time.monotonic() - encoded_started, 3),
                  original_indices=[pair['_pcflow_original_index'] for pair in pairs],
                  progresses=[pair['_pcflow_progress'] for pair in pairs],
                  windows=[pair['_pcflow_window'] for pair in pairs])
    session = (session_factory(pairs, loss_micro_batch_size=loss_micro_batch_size)
               if session_factory is not None and not scheduled else nullcontext())
    conditioning_started = time.monotonic()
    log_phase("conditioning_begin", videos=len(pairs))
    with session:
        log_phase("conditioning_end", elapsed_s=round(time.monotonic() - conditioning_started, 3))
        for start in range(0, len(pairs), loss_micro_batch_size):
            part = pairs[start:start + loss_micro_batch_size]
            fraction = len(part) / len(pairs)
            part_progress = part[0].get('_pcflow_progress', shared_progress)
            part_fields = dict(video=start + 1, videos=len(pairs), progress=part_progress)
            if scheduled:
                part_fields.update(original_index=part[0]['_pcflow_original_index'],
                                   window=part[0]['_pcflow_window'])
            forward_started = time.monotonic()
            log_phase("forward_begin", **part_fields)
            # The model limits BF16 to forward operators. Loss and the weighted
            # backward use FP32 and all splits share the same progress.
            if sampler is None:
                loss, progress = model(part, return_progress=True)
            else:
                loss, progress = model(part, progress=part_progress, return_progress=True)
            invalid = (~torch.isfinite(loss.detach())).to(torch.int32)
            if dist.is_initialized():
                # Make this decision on every rank before any FSDP backward collective.
                dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
            if invalid.item():
                raise RuntimeError("Non-finite training loss before backward")
            log_phase("forward_end", elapsed_s=round(time.monotonic() - forward_started, 3), **part_fields)
            backward_started = time.monotonic()
            log_phase("backward_begin", **part_fields)
            accelerator.backward(loss * fraction)
            log_phase("backward_end", elapsed_s=round(time.monotonic() - backward_started, 3), **part_fields)
            records.append((loss.detach(), progress, len(part), sum(len(pair["target"]) for pair in part)))
            already_weighted = getattr(model, "loss_components_progress_weighted", False)
            for key, value in model.loss_components.items():
                value = value.detach().float() * fraction
                if not already_weighted:
                    value = value * (1 - progress)
                component_sums[key] = component_sums.get(key, 0) + value
            del loss
    # One optimizer step follows all parts. These are fully weighted metrics,
    # so callers must not multiply by progress a second time.
    return records, component_sums
