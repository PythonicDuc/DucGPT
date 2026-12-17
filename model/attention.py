import torch
import torch.nn as nn
from . import layers

class MultiheadAttention(nn.Module):
    def __init__(self, embedding_dim, nums_head, head_dim):
        super().__init__()
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        self.projection = nn.Linear(embedding_dim, embedding_dim)
        self.nums_head = nums_head
        self.head_dim = head_dim
    def forward(self, embedding, Kcache = None, Vcache = None):
        query = self.query(embedding)
        key = self.key(embedding)
        value = self.value(embedding)
        query = query.reshape(embedding.shape[0], embedding.shape[1], self.nums_head, self.head_dim)
        key = key.reshape(embedding.shape[0], embedding.shape[1], self.nums_head, self.head_dim)
        value = value.reshape(embedding.shape[0], embedding.shape[1], self.nums_head, self.head_dim)
        past_length = Kcache.shape[2] if Kcache is not None else 0
        query = layers.RoPE(query.transpose(1, 2), past_length)
        key = layers.RoPE(key.transpose(1, 2), past_length)
        value = value.transpose(1, 2)
        if Kcache is not None:
            key = torch.cat([Kcache, key], dim=2)
        if Vcache is not None:
            value = torch.cat([Vcache, value], dim = 2)
        if Kcache is None:
            attention = torch.nn.functional.scaled_dot_product_attention(query, key, value, is_causal=True)
        else: 
            attention = torch.nn.functional.scaled_dot_product_attention(query, key, value, is_causal=False)
        attention = attention.transpose(1, 2)
        attention = attention.contiguous()
        attention = attention.reshape(embedding.shape[0], embedding.shape[1], embedding.shape[2])
        result = self.projection(attention)
        return result, key, value

                
        

