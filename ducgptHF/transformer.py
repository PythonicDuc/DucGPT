
import torch.nn as nn
from .attention import MultiheadAttention
from .layers import SwiGLU



class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, nums_head, head_dim, ffn_dim):
        super().__init__()
        self.multiHeadAttention = MultiheadAttention(embedding_dim, nums_head, head_dim)
        self.norm1 = nn.RMSNorm(embedding_dim)
        self.norm2 = nn.RMSNorm(embedding_dim)
        self.feedforward = SwiGLU(embedding_dim, ffn_dim)
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)
    def forward(self, embedding, key, value):
        norm1 = self.norm1(embedding)
        result, key, value = self.multiHeadAttention(norm1, key, value)
        result = self.dropout1(result)
        residual1 = embedding + result
        norm2 = self.norm2(residual1)
        feedforward = self.feedforward(norm2)
        feedforward = self.dropout2(feedforward)
        residual2 = residual1 + feedforward
        return residual2, key, value

