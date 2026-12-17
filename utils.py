import torch
import logging
from pathlib import Path
from tqdm import tqdm
import psutil
import os

def get_device():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    return device

def extract_number(text: str):
    number = ""
    for letter in text:
        try:
            int(letter)
        except Exception:
            continue
        else:
            number += letter
    return int(number)

def delete_data_from_folder(folder: Path):
    for file in tqdm(folder.iterdir(), desc = f"Deleting Files from {folder.name}", unit = "files"):
        if not file.is_file() or (file.suffix != ".bin" and file.suffix != ".pt"):
            continue
        Path.unlink(file)

def ram_usage():
    process = psutil.Process(os.getpid())
    ram_gb = process.memory_info().rss / (1000 ** 3)
    return ram_gb

def check_file_format(file: Path):
    wrong_format = not file.is_file() or (file.suffix != ".bin" and file.suffix != ".pt")
    return wrong_format

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)

logger = logging.getLogger(__name__)