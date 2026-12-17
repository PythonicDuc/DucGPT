import torch
from pathlib import Path
import utils
import metadata

def clear_buffer(buffer_dir: Path):
    for file in buffer_dir.iterdir():
        if file.is_file():
            file.unlink()

def store_train_shards(shard_index: int, stored_object, folder: Path, present_file: list, buffer: Path, labelled = False):
    available_indices = sorted([x for x in present_file if x < 9000])
    if shard_index in available_indices:
        shard_index = max(available_indices) + 1
    if labelled:
        path = folder/f"label_{shard_index:04d}.pt"
        buf = buffer/f"label_{shard_index:04d}.pt"
    else:
        path = folder/f"shard_{shard_index:04d}.pt"
        buf = buffer/f"shard_{shard_index:04d}.pt"
    torch.save(stored_object, buf)
    buf.rename(path)
    return shard_index

def store_validation_shards(shard_index: int, stored_object, folder: Path, present_file: list, buffer: Path, labelled = False):
    available_indices = sorted([x for x in present_file if x >= 9000])
    if shard_index in available_indices:
        shard_index = max(available_indices) + 1
    if labelled:
        path = folder/f"label_{shard_index:04d}.pt"
        buf = buffer/f"label_{shard_index:04d}.pt"
    else:
        path = folder/f"shard_{shard_index:04d}.pt"
        buf = buffer/f"shard_{shard_index:04d}.pt"
    torch.save(stored_object, buf)
    buf.rename(path)
    return shard_index

def program_split_boundaries(dataset_dir: Path, dataset_length: int, dataset_program_split: int):
    indices_turn = metadata.read_metadata(dataset_dir, "indices_turn")
    utils.logger.info(f"Subdataset {indices_turn}")
    split_size = dataset_length // dataset_program_split
    start_indices = (indices_turn - 1) * split_size
    if indices_turn != dataset_program_split:
        end_indices = indices_turn * split_size
    else:
        end_indices = dataset_length
    return start_indices, end_indices

def get_present_shard_index(folder: Path):
    present_file = []
    for file in folder.iterdir():
        if utils.check_file_format(file):
            continue
        file = file.name
        present_file.append(utils.extract_number(file))
    return sorted(present_file)

def clean_buffers(dataset_dir: Path):
    parsed_buffer = Path(dataset_dir/"parsed_buffer")
    chunked_buffer = Path(dataset_dir/"chunked_buffer")
    tokenized_buffer = Path(dataset_dir/"tokenized_buffer")
    binarized_buffer = Path(dataset_dir/"binarized_buffer")
    clear_buffer(parsed_buffer)
    clear_buffer(tokenized_buffer)
    clear_buffer(chunked_buffer)
    clear_buffer(binarized_buffer)

def clean_all_folders(dataset_dir: Path):
    parsed_buffer = Path(dataset_dir/"parsed_buffer")
    chunked_buffer = Path(dataset_dir/"chunked_buffer")
    tokenized_buffer = Path(dataset_dir/"tokenized_buffer")
    binarized_buffer = Path(dataset_dir/"binarized_buffer")
    parsed_data = Path(dataset_dir/"parsed_data")
    chunked_data = Path(dataset_dir/"chunked_data")
    tokenized_data = Path(dataset_dir/"tokenized_data")
    binarized_data = Path(dataset_dir/"binarized_data")
    chunked_label = Path(dataset_dir/"chunked_label")
    binarized_label = Path(dataset_dir/"binarized_label")
    clear_buffer(parsed_buffer)
    clear_buffer(tokenized_buffer)
    clear_buffer(chunked_buffer)
    clear_buffer(binarized_buffer)
    clear_buffer(parsed_data)
    clear_buffer(tokenized_data)
    clear_buffer(binarized_data)
    clear_buffer(chunked_label)
    clear_buffer(binarized_label)
    clear_buffer(chunked_data)

def classify_train_validation_indices(index, train_indices: list, validation_indices: list):
    if index >= 9000 and index in validation_indices:
        index = max(validation_indices) + 1
        validation_indices.append(index)
    elif index < 9000 and index in train_indices:
        index = max(train_indices) + 1
        train_indices.append(index)

def create_labels(tokenized_data: list, tokenizer, mask_id = -100):
    user_id = tokenizer.piece_to_id("<|user|>")
    assistant_id = tokenizer.piece_to_id("<|assistant|>")
    labelled_data = []
    assistant_mode = False
    for token in tokenized_data:
        if token == user_id:
            assistant_mode = False
        elif token == assistant_id:
            assistant_mode = True
        if assistant_mode:
            labelled_data.append(token)
        else:
            labelled_data.append(mask_id)

    return tokenized_data, labelled_data

