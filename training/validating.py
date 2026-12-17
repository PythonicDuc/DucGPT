import torch
from tqdm import tqdm

def validate(model, device, validationloader, criterion, shard_index):
    model.eval()
    validation_loss = []
    total_tokens = 0
    with torch.no_grad():
        progress = tqdm(validationloader, desc = f"Validating Shard {shard_index}", unit = "chunks")
        for x, y in progress:
            x = x.to(device)
            y = y.to(device)
            with torch.autocast(device.type, dtype = torch.bfloat16, enabled=device.type=="cuda"):
                prediction, key, value = model(x)
                prediction = prediction.reshape(-1, prediction.shape[-1])
                y = y.reshape(-1)
                loss = criterion(prediction, y)
            validation_loss.append(loss.item())
            progress.set_postfix(loss = loss.item())
            total_tokens += x.numel()
        mean_validate_loss = sum(validation_loss)/len(validation_loss)
        perplexity = torch.exp(torch.tensor(mean_validate_loss)).item()
        return mean_validate_loss, perplexity, total_tokens
