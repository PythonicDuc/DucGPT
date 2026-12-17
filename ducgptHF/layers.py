import torch
import torch.nn as nn
from torch.nn.functional import silu
def half_rotate(input):
    first_half, second_half = torch.chunk(input, 2, -1)
    return torch.cat([-second_half, first_half], -1)

def RoPE(input, start_position = 0):
    device = input.device
    seq_dim = input.shape[-2]
    head_dim = input.shape[-1]
    positions = torch.arange(start_position, start_position + seq_dim, device = device)
    indices = torch.arange(0, head_dim, 2, device = device)
    frequencies = 1/(10000**(indices/head_dim))
    angles = torch.outer(positions, frequencies)
    angles = torch.repeat_interleave(angles, 2, dim=-1)
    sin = torch.sin(angles)
    cos = torch.cos(angles)
    rotated = input*cos + half_rotate(input)*sin
    return rotated
    
class SwiGLU(nn.Module):
    def __init__(self, embedding_dim, ffd_dim):
        super().__init__()
        self.linear1 = nn.Linear(embedding_dim, ffd_dim)
        self.linear2 = nn.Linear(embedding_dim, ffd_dim)
        self.linear3 = nn.Linear(ffd_dim, embedding_dim)

    def forward(self, input):
        result = self.linear3(self.linear1(input)*silu(self.linear2(input)))
        return result

    