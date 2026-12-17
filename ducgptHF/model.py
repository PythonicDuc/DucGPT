import torch.nn as nn
from .transformer import TransformerBlock



class DucGPT(nn.Module):
    def __init__(self, vocab_size, hidden_layers, ffn_layers, num_heads, transformer_blocks):
        super().__init__()
        head_dim = hidden_layers//num_heads
        self.embedding = nn.Embedding(vocab_size, hidden_layers)
        self.transformer = nn.ModuleList([
            TransformerBlock(hidden_layers, num_heads, head_dim, ffn_layers) for _ in range(transformer_blocks)
        ])
        self.finalnorm = nn.RMSNorm(hidden_layers)
        self.linear = nn.Linear(hidden_layers, vocab_size)
        self.linear.weight = self.embedding.weight

    def forward(self, input, Kcache = None, Vcache = None):
        embedding = self.embedding(input)
        if Kcache is None:
            Kcache = []
        if Vcache is None:
            Vcache = []
        for index, transformer in enumerate(self.transformer):
            if index >= len(Kcache):
                key = None
                value = None
            else:
                key = Kcache[index]
                value = Vcache[index]
            embedding, key, value = transformer(embedding, key, value)
            if index >= len(Kcache):
                Kcache.append(key)
                Vcache.append(value)
            else:
                Kcache[index] = key
                Vcache[index] = value
        embedding = self.finalnorm(embedding)
        final_result = self.linear(embedding)
        return final_result, Kcache, Vcache

    







