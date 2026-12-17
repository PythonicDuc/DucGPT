from pathlib import Path
from dataset.dataset_utils import clean_all_folders
import json
BASE_DIR = Path(__file__).resolve().parent
health360ultrachat_dir = BASE_DIR/"dataset/health360ultrachat"
clean_all_folders(health360ultrachat_dir)
with open(f"{health360ultrachat_dir}/metadata.json", "r") as file:
    data = json.load(file)
for key in data.keys():
    if key == "indices_turn":
        data[key] = 1
    else:
        data[key] = 0
with open(f"{health360ultrachat_dir}/metadata.json", "w") as file:
    json.dump(data, file, indent=2)