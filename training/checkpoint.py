import torch

def load_epoch(model, optimizer, path):
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["processed_epoch"], checkpoint["best_validation_loss"]

def load_shard(model, optimizer, scheduler, path):
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    return checkpoint["processed_train_shard"], checkpoint["processed_validation_shard"], checkpoint["best_validation_loss"]

def save_checkpoint(model, optimizer, scheduler, processed_train_shard, processed_validation_shard, best_validation_loss, checkpoint_path):
    torch.save({
        "model": model.state_dict(), 
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "processed_train_shard": processed_train_shard,
        "processed_validation_shard": processed_validation_shard,
        "best_validation_loss": best_validation_loss
        }, checkpoint_path)
    
def save_model(processed_epoch, model, optimizer, model_path, best_validation_loss):
    torch.save({
        "processed_epoch": processed_epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_validation_loss": best_validation_loss
    }, model_path)







