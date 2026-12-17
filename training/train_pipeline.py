from . import checkpoint, engine
import utils
import os
from pathlib import Path
import math
import metadata
from .epoch import processing_epoch
import config


def train(model, trainloaders, validationloaders, epoch, checkpoint_path, model_path, pad_id, dataset_dir, grad_accumulation):
    device = utils.get_device()
    model = model.to(device)
    steps = engine.get_update_steps(trainloaders, grad_accumulation)
    setup = engine.getEngine(model, steps, epoch, config.MASK_ID)
    criterion, optimizer, LRscheduler = setup["loss"], setup["optimizer"], setup["LRscheduler"]
    train_shards = len(trainloaders)
    validation_shards = len(validationloaders)
    milestones = [math.ceil((i * train_shards) / validation_shards) for i in range(1, validation_shards + 1)]
    if os.path.exists(model_path):
        start_epoch, best_validation_loss = checkpoint.load_epoch(model, optimizer, model_path)
    else:
        start_epoch = 0
        best_validation_loss = float("inf")
    for i in range(start_epoch, epoch):
        best_validation_loss, model, optimizer = processing_epoch(
            epoch = i,
            model = model,
            dataset_dir = dataset_dir,
            trainloaders = trainloaders,
            validationloaders = validationloaders,
            milestones = milestones,
            criterion = criterion,
            optimizer = optimizer,
            LRscheduler = LRscheduler,
            grad_accumulation = grad_accumulation,
            checkpoint_path = checkpoint_path,
            best_validation_loss = best_validation_loss,
            device = device,
            model_path = model_path
        )
    checkpoint.save_model(0, model, optimizer, model_path, best_validation_loss)
    metadata.update_metadata_by_addition(dataset_dir, "indices_turn", 1)
    metadata.set_metadata_to_value(dataset_dir, "local_parsed_train_conversations", 0)
    metadata.set_metadata_to_value(dataset_dir, "local_parsed_validation_conversations", 0)
    binary_path = Path(dataset_dir/"binarized_data")
    label_path = Path(dataset_dir/"binarized_label")
    utils.delete_data_from_folder(binary_path)
    utils.delete_data_from_folder(label_path)


