from tqdm import tqdm

def tokenize(tokenizer, conversation):
    text = ""
    eos_id = tokenizer.eos_id()
    tokens = []
    for message in conversation:
        text = f"<|{message['role']}|>{message['content']}"
        text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<|newline|>")
        tokens += tokenizer.encode(text, out_type=int)
        if message['role'] == "assistant":
            tokens.append(eos_id)
    return tokens

def chunk(chunks, tokenized_dataset: list, context_length: int, shard_index: int, pad_id: int = 0):
    for start in tqdm(range(0, len(tokenized_dataset), context_length), desc=f"Chunking Shard {shard_index:04d}", unit = "tokens"):
        chunk = tokenized_dataset[start:start + context_length + 1]
        if len(chunk) < context_length + 1:
            chunk += [pad_id] * (context_length + 1 - len(chunk))
        chunks.append(chunk)

