import os
import shutil
from sentencepiece import SentencePieceProcessor
from transformers import PreTrainedTokenizer


class DucGPTTokenizer(PreTrainedTokenizer):

    vocab_files_names = {
        "vocab_file": "ducgpt_tokenizer.model"
    }

    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_file=None, **kwargs):

        if vocab_file is None:
            vocab_file = os.path.join(
                os.getcwd(),
                "ducgptHF",
                "ducgpt_tokenizer.model"
            )

        self.vocab_file = vocab_file

        self.sp_model = SentencePieceProcessor()
        self.sp_model.Load(vocab_file)

        super().__init__(
            unk_token="<unk>",
            bos_token="<s>",
            eos_token="</s>",
            pad_token="<pad>",
            **kwargs
        )

    @property
    def vocab_size(self):
        return self.sp_model.vocab_size()
    def get_vocab(self):
        return {
            self.sp_model.id_to_piece(i): i
            for i in range(self.vocab_size)
        }
    def _tokenize(self, text):
        return self.sp_model.encode(text, out_type=str)
    def _convert_token_to_id(self, token):
        return self.sp_model.piece_to_id(token)
    def _convert_id_to_token(self, index):
        return self.sp_model.id_to_piece(index)
    def save_vocabulary(self, save_directory, filename_prefix=None):
        if not os.path.isdir(save_directory):
            raise ValueError(f"{save_directory} is not a directory")
        filename = "ducgpt_tokenizer.model"
        if filename_prefix:
            filename = f"{filename_prefix}-{filename}"
        path = os.path.join(save_directory, filename)
        shutil.copyfile(self.vocab_file, path)
        return (path,)
DucGPTTokenizer.register_for_auto_class("AutoTokenizer")