import numpy as np
from tqdm import tqdm
from pathlib import Path
import torch
from . import dataset_utils
from . import preprocessor
import metadata
from . import splitter
import utils
import config
def build_parsed_files(dataset_dir: Path, parsed_train_dataset: list, parsed_validation_dataset: list, processed_train_data: int, processed_validation_data: int, train_shards: int, validation_shards: int):
    if parsed_train_dataset is not None:
        train_data = parsed_train_dataset[processed_train_data:]
        split_traindata = splitter.split_dataset_to_shards(train_data, train_shards)
    else:
        split_traindata = []
    if parsed_validation_dataset is not None:
        validation_data = parsed_validation_dataset[processed_validation_data:]
        split_validationdata = splitter.split_dataset_to_shards(validation_data, validation_shards)
    else:
        split_validationdata = []
    present_indices = dataset_utils.get_present_shard_index(dataset_dir/"parsed_data")
    shard_index = 1
    for piece in tqdm(split_traindata, desc = "Saving Parsed Train Shards", unit = "shards"):
        shard = dataset_utils.store_train_shards(
            shard_index=shard_index,
            stored_object=piece,
            folder=dataset_dir/"parsed_data",
            present_file=present_indices,
            buffer=dataset_dir/"parsed_buffer"
        )
        metadata.update_metadata_by_addition(dataset_dir, "parsed_train_conversations", len(piece))
        metadata.update_metadata_by_addition(dataset_dir, "local_parsed_train_conversations", len(piece))
        present_indices.append(shard)
        shard_index += 1
    shard_index = 9000
    for piece in tqdm(split_validationdata, desc = "Saving Parsed Validation Shards", unit = "shards"):
        shard = dataset_utils.store_validation_shards(
            shard_index=shard_index,
            stored_object=piece,
            folder=dataset_dir/"parsed_data",
            present_file=present_indices,
            buffer=dataset_dir/"parsed_buffer"
        )
        present_indices.append(shard)
        metadata.update_metadata_by_addition(dataset_dir, "parsed_validation_conversations", len(piece))
        metadata.update_metadata_by_addition(dataset_dir, "local_parsed_validation_conversations", len(piece))
        shard_index += 1
    

def tokenize_files(tokenizer, dataset_dir):
    parse_folder = Path(dataset_dir/"parsed_data")
    tokenize_folder = Path(dataset_dir/"tokenized_data")
    tokenize_buffer = Path(dataset_dir/"tokenized_buffer")
    files = dataset_utils.get_present_shard_index(parse_folder)
    if len(files) != 0:
        present_file = dataset_utils.get_present_shard_index(tokenize_folder)
        for index in files:
            parsed_path = parse_folder/f"shard_{index:04d}.pt"
            dataset = torch.load(parsed_path)
            tokenized_dataset = []
            conversations_finished = 0
            total_tokens = 0
            for conversation in tqdm(dataset, desc=f"Tokenizing Shard {index:04d}", unit="conv"):
                tokens = preprocessor.tokenize(tokenizer, conversation)
                tokenized_dataset.extend(tokens)
                tokenized_dataset.append(tokenizer.eos_id())
                total_tokens += len(tokens) + 1
                conversations_finished += 1
            if index < 9000:
                shard = dataset_utils.store_train_shards(index, tokenized_dataset, dataset_dir/"tokenized_data", present_file, tokenize_buffer)
            elif index >= 9000:
                shard = dataset_utils.store_validation_shards(index, tokenized_dataset, dataset_dir/"tokenized_data", present_file, tokenize_buffer)
            Path(parsed_path).unlink()
            metadata.update_metadata_by_addition(dataset_dir, "tokenized_conversations", conversations_finished)
            metadata.update_metadata_by_addition(dataset_dir=dataset_dir, key = "token_amount", add_amount = total_tokens)
            present_file.append(shard)


def chunk_files(context_length, dataset_dir, pad_id, tokenizer, mask_id = config.MASK_ID):
    chunk_folder = Path(dataset_dir/"chunked_data")
    tokenize_folder = Path(dataset_dir/"tokenized_data")
    chunk_buffer = Path(dataset_dir/"chunked_buffer")
    chunk_label = Path(dataset_dir/"chunked_label")
    files = dataset_utils.get_present_shard_index(tokenize_folder)
    if len(files) != 0:
        present_file = dataset_utils.get_present_shard_index(chunk_folder)
        for index in files:
            tokenized_path = tokenize_folder/f"shard_{index:04d}.pt"
            tokenized_dataset = torch.load(tokenized_path)
            tokenized_dataset, labelled_dataset = dataset_utils.create_labels(tokenized_dataset, tokenizer)
            chunks = []
            labelled_chunks = []
            preprocessor.chunk(chunks, tokenized_dataset, context_length, index, pad_id)
            preprocessor.chunk(labelled_chunks, labelled_dataset, context_length, index, mask_id)
            if index < 9000:
                shard = dataset_utils.store_train_shards(index, chunks, chunk_folder, present_file, chunk_buffer)
                dataset_utils.store_train_shards(index, labelled_chunks, chunk_label, present_file, chunk_buffer, labelled=True)
            elif index >= 9000:
                shard = dataset_utils.store_validation_shards(index, chunks, chunk_folder, present_file, chunk_buffer)
                dataset_utils.store_validation_shards(index, labelled_chunks, chunk_label, present_file, chunk_buffer, labelled=True)
            Path(tokenized_path).unlink()
            metadata.update_metadata_by_addition(dataset_dir, "chunked_tokens", len(tokenized_dataset))
            present_file.append(shard)
            
def binarize_files(dataset_dir: Path, binary_dtype):
    preprocessed_folder = Path(dataset_dir/"chunked_data")
    labelled_folder = Path(dataset_dir/"chunked_label")
    present_indices = dataset_utils.get_present_shard_index(dataset_dir/"binarized_data")
    present_train_indices = [index for index in present_indices if index < 9000]
    present_validation_indices = [index for index in present_indices if index >= 9000]
    for chunked_file in preprocessed_folder.iterdir():
        if utils.check_file_format(chunked_file):
            continue
        file_index = utils.extract_number(chunked_file.name)
        dataset_utils.classify_train_validation_indices(index = file_index, train_indices = present_train_indices, validation_indices = present_validation_indices)
        shard = torch.load(chunked_file)
        total_tokens = 0
        buffer_path = dataset_dir/f"binarized_buffer/shard_{file_index:04d}.bin"
        real_path = dataset_dir/f"binarized_data/shard_{file_index:04d}.bin"
        with open(buffer_path, "wb") as binary_file:
            for chunk in tqdm(shard, desc = f"Binarizing Shard {file_index}", unit = "chunks"):
                np.array(chunk, dtype=binary_dtype).tofile(binary_file)
                total_tokens += len(chunk)
        buffer_path.rename(real_path)
        metadata.update_metadata_by_addition(dataset_dir, "binarized_tokens", total_tokens)
        Path(chunked_file).unlink()
    for chunked_file in labelled_folder.iterdir():
        if utils.check_file_format(chunked_file):
            continue
        file_index = utils.extract_number(chunked_file.name)
        dataset_utils.classify_train_validation_indices(index = file_index, train_indices = present_train_indices, validation_indices = present_validation_indices)
        shard = torch.load(chunked_file)
        total_tokens = 0
        buffer_path = dataset_dir/f"binarized_buffer/label_{file_index:04d}.bin"
        real_path = dataset_dir/f"binarized_label/label_{file_index:04d}.bin"
        with open(buffer_path, "wb") as binary_file:
            for chunk in tqdm(shard, desc = f"Binarizing Label {file_index}", unit = "chunks"):
                np.array(chunk, dtype=binary_dtype).tofile(binary_file)
                total_tokens += len(chunk)
        buffer_path.rename(real_path)
        Path(chunked_file).unlink()
    
    
def extract_binarized_files(dataset_dir: Path, binary_dtype = np.int16):
    train_data_list = []
    validation_data_list = []
    train_label_list = []
    validation_label_list = []
    binarized_folder = Path(dataset_dir/"binarized_data")
    binarized_labels = Path(dataset_dir/"binarized_label")
    for file in tqdm(sorted(binarized_folder.iterdir()), desc = "Extracting Binarized Files", unit = "files"):
        if utils.check_file_format(file):
            continue
        shard_index = utils.extract_number(str(file.name))
        tokens = np.memmap(file, dtype = binary_dtype, mode = "r")
        if shard_index < 9000:
            train_data_list.append(tokens)
        else:
            validation_data_list.append(tokens)
    for file in tqdm(sorted(binarized_labels.iterdir()), desc = "Extracting Binarized Labels", unit = "files"):
        if utils.check_file_format(file):
            continue
        shard_index = utils.extract_number(str(file.name))
        tokens = np.memmap(file, dtype = binary_dtype, mode = "r")
        if shard_index < 9000:
            train_label_list.append(tokens)
        else:
            validation_label_list.append(tokens)
    return train_data_list, validation_data_list, train_label_list, validation_label_list
        