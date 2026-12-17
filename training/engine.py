import torch.nn as nn
import torch.optim as optim
import math


def get_update_steps(trainloaders, grad_accumulation):
    return sum(
        math.ceil(len(loader) / grad_accumulation)
        for loader in trainloaders
    )

def getEngine(model, steps, epoch, mask_id = -100, split_ratio = 0.05):
    criterion = nn.CrossEntropyLoss(ignore_index = mask_id)
    optimizer = optim.AdamW(model.parameters(), lr = 0.001, weight_decay= 0.01)
    total_steps = steps*epoch
    warmup_steps = int(total_steps*split_ratio)
    warmupLR = optim.lr_scheduler.LinearLR(optimizer, start_factor = 0.01, end_factor = 1.0, total_iters=warmup_steps)
    cosineLR = optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps-warmup_steps)
    LRscheduler = optim.lr_scheduler.SequentialLR(optimizer, [warmupLR, cosineLR], [warmup_steps])
    return {"loss": criterion, "optimizer": optimizer, "LRscheduler": LRscheduler}
