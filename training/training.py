from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm
import torch


def train_epoch(model, dataloader, device, criterion, optimizer, LRscheduler, grad_accumulation: int, shard_index: int):
    model.train()
    train_loss = 0
    gradientNorm_loss = 0
    compute_count = 0
    progress = tqdm(total = len(dataloader), desc = f"Training Shard {shard_index:04d}", unit = "chunks")
    total_tokens = 0
    for batch_index, (x, y) in enumerate(dataloader):
        x = x.to(device)
        y = y.to(device)
        grad_accumulation_check_for_zero_grad = (batch_index)%grad_accumulation == 0
        grad_accumulation_check_for_optimizer = (batch_index + 1)%grad_accumulation == 0
        if grad_accumulation_check_for_zero_grad:
            optimizer.zero_grad()
        with torch.autocast(device.type, dtype = torch.bfloat16, enabled=device.type=="cuda"):
            prediction, key, value = model(x)
            prediction = prediction.reshape(-1, prediction.shape[-1])
            y = y.reshape(-1)
            loss = criterion(prediction, y)
        (loss/grad_accumulation).backward()
        if grad_accumulation_check_for_optimizer or len(dataloader) == batch_index + 1:
            gradient_norm = clip_grad_norm_(model.parameters(), max_norm = 1.0, error_if_nonfinite=False)
            optimizer.step()
            LRscheduler.step()
            train_loss += loss.item()
            gradientNorm_loss += gradient_norm.item()
            compute_count += 1
        progress.set_postfix(Loss = f"{loss.item():.4f}")
        progress.update(1)
        total_tokens += x.numel()

    mean_train_loss = train_loss/compute_count
    mean_gradient_loss = gradientNorm_loss/compute_count
    return mean_train_loss, mean_gradient_loss, total_tokens

