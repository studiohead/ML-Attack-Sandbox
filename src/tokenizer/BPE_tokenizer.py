from tokenizers import Tokenizer


class BPETokenizer:
    def __init__(self, prebuilt="gpt2"):
        self.tokenizer = Tokenizer.from_pretrained(prebuilt)

    def encode(self, text, add_special_tokens=True):
        ids = self.tokenizer.encode(text).ids
        if add_special_tokens:
            sos = self.tokenizer.token_to_id("<s>") or 0
            eos = self.tokenizer.token_to_id("</s>") or 0
            return [sos] + ids + [eos]
        return ids

    def decode(self, ids):
        return self.tokenizer.decode(ids)