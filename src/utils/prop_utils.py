# src/data_handling.py

import torch


def get_device():
    """
    Automatically selects the best available device (MPS on M-series Mac, otherwise CPU).
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model):
    """
    Calculates the total number of trainable parameters in a PyTorch model.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def generate_causal_mask(seq_len, device):
    """
    Creates a causal (look-ahead) mask for decoder self-attention.
    It prevents attention to future tokens.
    Shape: (1, 1, seq_len, seq_len)
    """
    # Create an upper triangular matrix of ones, starting from diagonal 1
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
    # Invert the mask (0s in the upper triangle, 1s on/below diagonal)
    # Unsqueeze to get (1, 1, seq_len, seq_len) for broadcasting
    return mask.unsqueeze(0).unsqueeze(0) == 0
