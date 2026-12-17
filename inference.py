import torch
import config


def generate(prompt, model, tokenizer, topk=config.TOP_K, topp=config.TOP_P,
    temp=config.TEMPERATURE, freq_pen=config.FREQ_PEN, pres_pen=config.PRESENCE_PEN,
    rep_pen=config.REP_PEN, max_length=config.MAX_LENGTH):
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        tokens = tokenizer.encode(prompt, out_type=int)
        prompt_tokens = tokens.copy()
        prompt_length = len(prompt_tokens)
        response_tokens = []
        assistant_token = tokenizer.encode("<|assistant|>", out_type=int)[1]
        tokens = torch.tensor([tokens], dtype=torch.long, device=device)
        Kcache = []
        Vcache = []
        for _ in range(max_length):
            if not Kcache:
                model_input = tokens
            else:
                model_input = next_token
            prediction, Kcache, Vcache = model(model_input, Kcache, Vcache)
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
            logits = logits / temp
            values, indices = torch.topk(logits, topk, dim=-1)
            probs = torch.softmax(values, dim=-1)
            sorted_probs, sorted_positions = torch.sort(probs, descending=True, dim=-1)
            sorted_indices = torch.gather(indices, -1, sorted_positions)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_mask = cumulative_probs > topp
            sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()
            sorted_mask[:, 0] = False
            sorted_probs[sorted_mask] = 0.0
            sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
            sampled_position = torch.multinomial(sorted_probs, num_samples=1)
            next_token = torch.gather(sorted_indices, -1, sampled_position)
            next_token_id = int(next_token.item())
            if next_token_id == tokenizer.eos_id():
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
        text = tokenizer.decode(response_tokens)
        return text