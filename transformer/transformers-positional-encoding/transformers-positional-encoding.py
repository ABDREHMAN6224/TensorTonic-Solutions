import torch
import math

def positional_encoding(seq_length: int, d_model: int) -> torch.Tensor:

    positional_embedding = torch.zeros(seq_length, d_model)

    positions = torch.arange(seq_length).unsqueeze(1)

    even_indices = torch.arange(0, d_model, 2)
    denom = 10000 ** (even_indices / d_model)

    positional_embedding[:, 0::2] = torch.sin(positions / denom)
    positional_embedding[:, 1::2] = torch.cos(positions / denom)

    return positional_embedding