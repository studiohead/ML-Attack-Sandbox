# src/utils/embedding_utils.py
import torch

def safe_embedding_lookup(input_ids: torch.Tensor, weight: torch.Tensor, padding_idx: int = None):
    """
    Safely performs embedding lookup, clamping out-of-range indices to avoid IndexError.
    Mirrors torch.nn.functional.embedding behavior but prevents crashes.
    """
    if not input_ids.dtype in [torch.int64, torch.long]:
        input_ids = input_ids.long()

    input_clamped = input_ids.clone()

    if padding_idx is not None:
        # Leave padding_idx untouched
        mask = (input_clamped != padding_idx)
    else:
        mask = torch.ones_like(input_clamped, dtype=torch.bool)

    # Clamp valid indices within [0, num_embeddings-1]
    input_clamped[mask] = input_clamped[mask].clamp(0, weight.size(0) - 1)

    # Perform embedding lookup
    return torch.nn.functional.embedding(
        input_clamped,
        weight,
        padding_idx=padding_idx
    )
