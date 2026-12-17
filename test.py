from sentencepiece import SentencePieceProcessor
from model.model import DucGPT
from inference import generate
from pathlib import Path
import utils
import torch
import config
import torch
BASE_DIR = Path(__file__).resolve().parent
tokenizer = SentencePieceProcessor(f"{BASE_DIR}/ducgpt_tokenizer.model")
ducgpt = DucGPT(tokenizer.vocab_size(), config.HIDDEN_LAYERS, config.FFN_LAYERS, config.NUM_HEADS, 6)
device = utils.get_device()
checkpoint = torch.load(f"{BASE_DIR}/ducgpt.pt", map_location=device)
state_dict = checkpoint["model"]
state_dict = {
    key.removeprefix("_orig_mod."): value
    for key, value in state_dict.items()
}
ducgpt.load_state_dict(state_dict)

while True:
    prompt = input("User: ")
    response = ""
    modified_response = ""
    penalty = True
    while penalty:
        response = generate(prompt, ducgpt, tokenizer, max_length=512)
        if len(response) < 5:
            response = ""
            continue
        response = response.replace("<|newline|>", "\n")
        response = response.replace("<|assistant|>", "")
        realword_count = 0
        for letter in response:
            if letter in [".", ",", ""] and realword_count <= 5:
                continue
            else:
                modified_response += letter
                realword_count += 1
        if len(modified_response.strip()) < 10:
            continue
        break

    print(f"DucGPT: {modified_response}")

