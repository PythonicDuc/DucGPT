from tqdm import tqdm
from dataset.dataset_utils import program_split_boundaries
def parse_dataset(dataset, dataset_dir, dataset_program_split):
    dataset_copy = []
    start_indices, end_indices = program_split_boundaries(dataset_dir, len(dataset["train"]["text"]), dataset_program_split)
    progress = tqdm(dataset["train"]["text"][start_indices:end_indices], desc="Copying Dataset", unit="conv")
    for conversation in progress:
        conv = []
        parts = conversation.split("### Input:")
        for piece in parts[1:]:
            messages = piece.split("### Response:")
            if len(messages) < 2:
                continue
            conv.append({"content": messages[0], "role": "user"})
            conv.append({"content": messages[1], "role": "assistant"})
        dataset_copy.append(conv)
    return dataset_copy


