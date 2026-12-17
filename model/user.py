from transformers import PretrainedConfig, PreTrainedModel
from .model import DucGPT

class DucGPTConfig(PretrainedConfig):
    model_type = "ducgpt"
    def __init__(self, vocab_size=32000, hidden_layer=256, ffn_size=1024, num_heads=16, num_transformers=6, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_layer = hidden_layer
        self.ffn_size = ffn_size
        self.num_heads = num_heads
        self.num_hidden_layers = num_transformers

class DucGPTForCausalLM(PreTrainedModel):
    config_class = DucGPTConfig
    def __init__(self, config):
        super().__init__(config)
        self.model = DucGPT(
            config.vocab_size,
            config.hidden_layer,
            config.ffn_size,
            config.num_heads,
            config.num_hidden_layers
        )
    def forward(self, input_ids, Kcache=None, Vcache=None):
        return self.model(input_ids, Kcache, Vcache)

DucGPTConfig.register_for_auto_class()
DucGPTForCausalLM.register_for_auto_class("AutoModelForCausalLM")