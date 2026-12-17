from pathlib import Path
import utils
from . import checkpoint
from .training import train_epoch
from .validating import validate
import metadata
import os
BASE_DIR = Path(__file__).resolve().parent
def processing_epoch(epoch: int, model, device, trainloaders: list, validationloaders: list, 
                    milestones: list, criterion, optimizer, LRscheduler, grad_accumulation,
                    checkpoint_path: Path, dataset_dir: Path, best_validation_loss, model_path: Path):
    utils.logger.info(f"Epoch {epoch+1} starts")
    if os.path.exists(checkpoint_path):
        train_index, validation_index, best_validation_loss = checkpoint.load_shard(model, optimizer, LRscheduler, checkpoint_path)
    else:
        train_index = 0
        validation_index = 0
    trainloaders = trainloaders[train_index:]
    for trainloader in trainloaders:
        train_loss, gradient_loss, trained_tokens = train_epoch(model, trainloader, device, criterion, optimizer, LRscheduler, grad_accumulation, train_index+1)
        metadata.update_metadata_by_addition(dataset_dir, "trained_tokens", trained_tokens)
        utils.logger.info(f"Average Train Loss: {train_loss:2f}")
        utils.logger.info(f"Average Gradient Loss: {gradient_loss:2f}")
        if (train_index+1) in milestones:
            validate_loss, perplexity, validated_tokens = validate(model, device, validationloaders[validation_index], criterion, validation_index+1)
            validation_index += 1
            metadata.update_metadata_by_addition(dataset_dir, "validated_tokens", validated_tokens)
            utils.logger.info(f"Average Validation Loss: {validate_loss:2f}")
            utils.logger.info(f"Average Perplexity: {perplexity:2f}")
            if validate_loss < best_validation_loss:
                checkpoint.save_checkpoint(model, optimizer, LRscheduler, train_index+1, validation_index, validate_loss, checkpoint_path)
                best_validation_loss = validate_loss
                utils.logger.info(f"Validation Shard {validation_index:04d} saved")
            else:
                checkpoint.save_checkpoint(model, optimizer, LRscheduler, train_index+1, validation_index, best_validation_loss, checkpoint_path)
                utils.logger.info(f"Validation loss increased, Validation Shard {validation_index:04d} not saved")
        train_index += 1
    checkpoint.save_model(epoch+1, model, optimizer, model_path, best_validation_loss)
    if os.path.exists(checkpoint_path):
        Path.unlink(checkpoint_path)
    return best_validation_loss, model, optimizer