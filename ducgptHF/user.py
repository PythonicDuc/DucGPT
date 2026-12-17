from transformers import PretrainedConfig, PreTrainedModel, GenerationMixin
from transformers.modeling_outputs import CausalLMOutput
from .model import DucGPT
import torch

class DucGPTConfig(PretrainedConfig):
    model_type = "ducgpt"
    def __init__(self, vocab_size=32000, hidden_layer=256, ffn_size=1024, num_heads=16, num_transformers=6, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_layer = hidden_layer
        self.ffn_size = ffn_size
        self.num_heads = num_heads
        self.num_hidden_layers = num_transformers
        

class DucGPTForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = DucGPTConfig
    _tied_weights_keys = [
        "model.linear.weight",
    ]
    def __init__(self, config):
        super().__init__(config)
        self.model = DucGPT(
            config.vocab_size,
            config.hidden_layer,
            config.ffn_size,
            config.num_heads,
            config.num_hidden_layers
        )
        self.post_init()
    def forward(self, input_ids, attention_mask=None, Kcache=None, Vcache=None, use_cache=False, **kwargs):
        logits, Kcache, Vcache = self.model(input_ids, Kcache, Vcache)
        return CausalLMOutput(logits=logits)
    def GENERATE(self, input_ids, top_k=5, top_p=0.9, temperature=0.5, freq_pen=0.5, pres_pen=0.5, rep_pen=2.0, max_length=100):
        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            tokens = input_ids.to(device)
            prompt_tokens = tokens[0].tolist()
            prompt_length = len(prompt_tokens)
            response_tokens = []
            assistant_token = 5
            eos_token = 3
            Kcache = []
            Vcache = []
            for _ in range(max_length):
                if not Kcache:
                    model_input = tokens
                else:
                    model_input = next_token
                prediction, Kcache, Vcache = self.model(model_input, Kcache, Vcache)
                logits = prediction[:, -1, :]
                if rep_pen != 1.0:
                    previous_tokens = tokens[0].unique()
                    for token_id in previous_tokens:
                        token_id = token_id.item()
                        if logits[0, token_id] > 0:
                            logits[0, token_id] /= rep_pen
                        else:
                            logits[0, token_id] *= rep_pen
                if freq_pen != 0.0 or pres_pen != 0.0:
                    token_counts = torch.bincount(tokens[0], minlength=logits.shape[-1]).to(logits.device)
                    if freq_pen != 0.0:
                        logits -= freq_pen * token_counts
                    if pres_pen != 0.0:
                        logits -= pres_pen * (token_counts > 0).float()
                logits = logits / temperature
                values, indices = torch.topk(logits, top_k, dim=-1)
                probs = torch.softmax(values, dim=-1)
                sorted_probs, sorted_positions = torch.sort(probs, descending=True, dim=-1)
                sorted_indices = torch.gather(indices, -1, sorted_positions)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                sorted_mask = cumulative_probs > top_p
                sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()
                sorted_mask[:, 0] = False
                sorted_probs[sorted_mask] = 0.0
                sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
                sampled_position = torch.multinomial(sorted_probs, num_samples=1)
                next_token = torch.gather(sorted_indices, -1, sampled_position)
                next_token_id = int(next_token.item())
                if next_token_id == eos_token:
                    break
                if not response_tokens:
                    if next_token_id == assistant_token:
                        tokens = torch.cat([tokens, next_token], dim=-1)
                        continue
                response_tokens.append(next_token_id)
                tokens = torch.cat([tokens, next_token], dim=-1)
                if len(response_tokens) >= prompt_length:
                    if response_tokens[:prompt_length] == prompt_tokens:
                        print("Detected prompt copying.")
                        response_tokens = response_tokens[prompt_length:]
            return torch.tensor(response_tokens, dtype=torch.long, device=device)
DucGPTConfig.register_for_auto_class()
DucGPTForCausalLM.register_for_auto_class("AutoModelForCausalLM")