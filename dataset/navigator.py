from pathlib import Path
import numpy as np
from . import dataset_utils, splitter, filesystem, pipeline
import metadata
from utils import logger
def get_cleaned_data(
        dataset, dataset_dir: Path, parser, tokenizer, 
        context_length, train_shards: int, validation_shards: int, 
        train_validation_split_ratio: float, batch_size, dataset_program_split, 
        nums_workers: int, prefetch_factor: int,
        binary_dtype = np.int16
        ):
    dataset_utils.clean_buffers(dataset_dir)
    raw_dataset = parser(dataset, dataset_dir, dataset_program_split)
    train_data, validation_data = splitter.train_validation_split(raw_dataset, train_validation_split_ratio)
    processed_train_data = metadata.read_metadata(dataset_dir, "local_parsed_train_conversations")
    processed_validation_data = metadata.read_metadata(dataset_dir, "local_parsed_validation_conversations")

    
    #Engineering Flaw 
    first_condition = len(train_data) != processed_train_data
    second_condition = len(validation_data) != processed_validation_data
    if first_condition and second_condition:
        filesystem.build_parsed_files(dataset_dir, train_data, validation_data, processed_train_data, processed_validation_data, train_shards, validation_shards)
    elif first_condition:
        filesystem.build_parsed_files(dataset_dir, train_data, None, processed_train_data, processed_validation_data, train_shards, validation_shards)
    elif second_condition:
        filesystem.build_parsed_files(dataset_dir, None, validation_data, processed_train_data, processed_validation_data, train_shards, validation_shards)
    #Engineering Flaw 



    logger.info("Parsing completed, moving on to tokenizing")
    filesystem.tokenize_files(tokenizer, dataset_dir)
    logger.info("Tokenizing completed, moving on to chunking")


    #My future self, fix the chunking
    filesystem.chunk_files(context_length, dataset_dir, tokenizer.pad_id(), tokenizer)
    logger.info("Chunking completed, moving on to binarizing")
    #My future self, fix the chunking


    filesystem.binarize_files(dataset_dir, binary_dtype)
    logger.info("Binarizing completed")
    binarized_train_list, binarized_validation_list, binarized_train_labels, binarized_validation_labels = filesystem.extract_binarized_files(dataset_dir=dataset_dir)
    train_dataloader_list = pipeline.list_of_dataloaders(
        data_list=binarized_train_list,
        label_list = binarized_train_labels,
        context_length=context_length,
        batch_size = batch_size,
        nums_workers = nums_workers,
        prefetch = prefetch_factor,
        shuffle=True
    )
    validation_loader = pipeline.list_of_dataloaders(
        data_list=binarized_validation_list,
        label_list=binarized_validation_labels,
        context_length=context_length,
        batch_size = batch_size,
        nums_workers = nums_workers,
        prefetch = prefetch_factor,
        shuffle=False
    )
    return train_dataloader_list, validation_loader













