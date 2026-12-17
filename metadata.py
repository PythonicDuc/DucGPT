from pathlib import Path
import json
def update_metadata_by_addition(dataset_dir: Path, key: str, add_amount: int):
    with open(f"{dataset_dir}/metadata.json", "r") as file:
        json_data = json.load(file)
    json_data[key] += add_amount
    with open(f"{dataset_dir}/metadata.json", "w") as file:
        json.dump(json_data, file, indent = 2)

def read_metadata(dataset_dir, key):
    with open(f"{dataset_dir}/metadata.json", "r") as file:
        json_data = json.load(file)
    return json_data[key]

def set_metadata_to_value(dataset_dir: Path, key: str, value):
    with open(f"{dataset_dir}/metadata.json", "r") as file:
        json_data = json.load(file)
    json_data[key] = value
    with open(f"{dataset_dir}/metadata.json", "w") as file:
        json.dump(json_data, file, indent = 2)

