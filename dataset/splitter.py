import random
from tqdm import tqdm

def train_validation_split(dataset, split_ratio):
    data_copy = dataset.copy()
    random.shuffle(data_copy)
    split = int(len(data_copy) * split_ratio)
    train_data = data_copy[:split]
    validation_data = data_copy[split:]
    return train_data, validation_data

def split_dataset_to_shards(dataset, amount):
    split_data = []
    border = len(dataset) // amount
    for i in tqdm(range(amount), desc = "Slicing Shards", unit = "shards"):
        start = i * border
        if i == amount - 1:
            end = len(dataset)
        else:
            end = (i + 1) * border
        split_data.append(dataset[start:end])
    return split_data