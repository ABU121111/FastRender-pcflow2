"""Permute the same global batch to group similar causal-decoder workloads."""
from __future__ import annotations

import torch
import torch.distributed as dist
from torch.nn import functional as F

from pcflow_losses import choose_feature_window, perceptual_weight


def _gather(value):
    if not dist.is_initialized():
        return value
    result = value.new_empty((value.shape[0] * dist.get_world_size(), *value.shape[1:]))
    dist.all_gather_into_tensor(result, value.contiguous())
    return result


@torch.no_grad()
def schedule_encoded_pairs(encoded, counts, progress, options, generator):
    """Keep every original sample, progress and window; change only its owner.

    Each encoded item is (source, reference, text_context, target), batch size 1.
    Frozen encoder outputs are gathered without any arithmetic or dtype casts.
    The selected local copies release the temporary global latent buffers.
    """
    local_size = len(encoded)
    if not local_size or local_size != len(counts):
        raise ValueError('Expected matching, nonempty encoded samples and counts')
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    device = encoded[0][0].device
    if dist.is_initialized():
        sizes = _gather(torch.tensor([[local_size]], device=device, dtype=torch.int64))
        if not torch.all(sizes == local_size):
            raise ValueError('Scheduled ranks must have equal local batch sizes')
    lam = perceptual_weight(progress, options.get('lambda_min', 0),
                            options.get('lambda_max', .5),
                            options.get('lambda_start_progress', .5))
    metadata = []
    for item, count in zip(encoded, counts, strict=True):
        if any(value.dtype != torch.float32 or value.requires_grad for value in item):
            raise ValueError('Expected frozen FP32-valued encoder outputs')
        if any(value.shape[0] != 1 for value in item):
            raise ValueError('Schedule one video per loss forward')
        window = choose_feature_window(item[0].shape[2], options.get('feature_window_latents', 5),
                                       generator=generator) if lam > 0 else (-1, -1)
        metadata.append([progress, *window, count, item[2].shape[1]])
    # Float64 metadata preserves the original Python progress value exactly.
    global_metadata = _gather(torch.tensor(metadata, device=device, dtype=torch.float64)).cpu().tolist()
    order = sorted(range(len(global_metadata)),
                   key=lambda i: (global_metadata[i][1] >= 0, global_metadata[i][2], i))
    owned = [order[offset * world_size + rank] for offset in range(local_size)]
    indices = torch.tensor(owned, device=device, dtype=torch.int64)
    maximum_text = max(int(row[4]) for row in global_metadata)
    fields = []
    for field in range(4):
        values = [item[field] for item in encoded]
        if field == 2:
            values = [F.pad(value, (0, 0, 0, maximum_text - value.shape[1])) for value in values]
        gathered = _gather(torch.cat(values, dim=0))
        fields.append(gathered.index_select(0, indices))
        del gathered
    pairs = []
    for local_index, original_index in enumerate(owned):
        p, start, end, count, text_length = global_metadata[original_index]
        tensors = [value[local_index:local_index+1] for value in fields]
        # Extra padding used for communication must never enter cross-attention.
        tensors[2] = tensors[2][:, :int(text_length)]
        pairs.append({
            '_pcflow_encoded': tuple(tensors),
            '_pcflow_progress': p,
            '_pcflow_window': (int(start), int(end)),
            '_pcflow_original_index': original_index,
            'target': range(int(count)),
        })
    return pairs
