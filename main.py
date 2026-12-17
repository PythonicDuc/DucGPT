import os
from datasets import load_dataset
import config
from model import model
from dataset.navigator import get_cleaned_data
from training.train_pipeline import train
from sentencepiece import SentencePieceProcessor
from pathlib import Path
import torch
from dataset.health360ultrachat.parse import parse_dataset
print(f"Running main.py | PID = {os.getpid()} | __name__ = {__name__}")
def main():
    BASE_DIR = Path(__file__).resolve().parent
    health360ultrachat_dir = BASE_DIR/"dataset/health360ultrachat"
    tokenizer = SentencePieceProcessor(f"{BASE_DIR}/ducgpt_tokenizer.model")
    dataset = load_dataset("health360/Ultrachat-Multiple-Conversations-Alpaca-Tinyllama-Tokenized")
    print("Entered main()")
    train_loaders, validation_loaders = get_cleaned_data(
        dataset = dataset, 
        dataset_dir=health360ultrachat_dir,
        parser = parse_dataset,
        tokenizer = tokenizer,
        context_length=config.MAX_LENGTH,
        train_shards = config.TRAIN_SHARDS,
        validation_shards = config.VALIDATION_SHARDS,
        train_validation_split_ratio=0.95,
        batch_size=config.BATCH_SIZE,
        dataset_program_split=config.DATASET_PROGRAM_SPLIT,
        nums_workers=config.NUM_WORKERS,
        prefetch_factor=config.PREFETCH_FACTOR
    )
    ducgpt = model.DucGPT(tokenizer.get_piece_size(), config.HIDDEN_LAYERS, config.FFN_LAYERS, config.NUM_HEADS, 6)
    if config.TORCH_COMPILE:
        ducgpt = torch.compile(ducgpt)
    train(
        model = ducgpt,
        trainloaders=train_loaders,
        validationloaders=validation_loaders,
        epoch = config.EPOCHS,
        model_path = BASE_DIR/"training/model.pt",
        checkpoint_path = BASE_DIR/"training/checkpoint.pt",
        pad_id = tokenizer.pad_id(),
        dataset_dir = health360ultrachat_dir,
        grad_accumulation = config.GRADIENT_ACCUMULATION
    )

if __name__ == "__main__":
    main()
