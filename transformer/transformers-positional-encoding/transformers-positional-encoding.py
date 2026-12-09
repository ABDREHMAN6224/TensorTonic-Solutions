import torch
import math

def positional_encoding(seq_length: int, d_model: int) -> torch.Tensor:
    """
    Returns the sinusoidal position matrix as a tensor with shape
    (seq_length, d_model) and dtype float32 or float64.
    """
    matrix = torch.zeros(seq_length, d_model)

    for pos in range(seq_length):
        for i in range(d_model // 2):
            angle = pos / math.pow(10000, 2 * i / d_model)

            matrix[pos, 2 * i] = math.sin(angle)
            matrix[pos, 2 * i + 1] = math.cos(angle)

    return matrix