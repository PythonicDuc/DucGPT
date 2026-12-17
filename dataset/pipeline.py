from torch.utils.data import Dataset, DataLoader
import torch
from tqdm import tqdm
import utils
import numpy as np
class DucGPTDataset(Dataset):
    def __init__(self, data, label):
        self.data = data
        self.label = label
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        x_sample = torch.tensor(self.data[index], dtype=torch.long)
        y_sample = torch.tensor(self.label[index], dtype=torch.long)
        x = x_sample[:-1]
        y = y_sample[1:]
        return x, y

def list_of_dataloaders(data_list: list[np.memmap], label_list: list[np.memmap], context_length: int, batch_size: int, nums_workers: int, prefetch: int, shuffle: bool = True):
    if nums_workers == 0:
        persistence = False
        prefetch = None
    else:
        persistence = True
    device = utils.get_device()
    dataloader_list = []
    progress = tqdm(total = len(data_list), desc = "Creating List of Dataloaders", unit = "blocks")
    for index in range(len(data_list)):
        data = data_list[index]
        label = label_list[index]
        data_chunks = data.reshape(-1, context_length + 1)
        label_chunks = label.reshape(-1, context_length + 1)
        dataset = DucGPTDataset(data_chunks, label_chunks)
        dataloader_list.append(DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=nums_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=persistence,
            prefetch_factor=prefetch,
            drop_last = True
        ))
        progress.update(1)
    return dataloader_list
